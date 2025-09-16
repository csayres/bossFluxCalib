from astropy.io import fits
from astropy.time import Time, TimeDelta
from astropy.table import Table
from astropy.wcs import WCS
import pandas
import glob
from multiprocessing import Pool
import os
import numpy
from functools import partial

from coordio.guide import SolvePointing
from coordio.defaults import calibration, PLATE_SCALE
from coordio.transforms import FVCTransformAPO, FVCTransformLCO
from coordio.utils import radec2wokxy

from findFiberCenter import fractionalFlux

import warnings
warnings.filterwarnings("ignore", message="Warning! Coordinate far off telescope optical axis conversion may be bogus")

CENTTYPE = "flex"
CORES = 25


def spec_paths(site, mjd):
    # probably switch to sdss access
    rawAp = "/uufs/chpc.utah.edu/common/home/sdss50/sdsswork/data/apogee/%s/%i"%(site.lower(), mjd)
    rawBoss = "/uufs/chpc.utah.edu/common/home/sdss50/sdsswork/data/boss/spectro/%s/%i"%(site.lower(), mjd)
    return rawAp, rawBoss


def gfa_path(site, mjd):
    return "/uufs/chpc.utah.edu/common/home/sdss50/sdsswork/data/gcam/%s/%i"%(site.lower(), mjd)


def fvc_path(site, mjd):
    return "/uufs/chpc.utah.edu/common/home/sdss50/sdsswork/data/fcam/%s/%i"%(site.lower(), mjd)


def confSummary_path(configID, site):
    site = site.lower()
    confStr = str(configID).zfill(6)[:-2] + "XX"
    confStr2 = str(configID).zfill(6)[:-3] + "XXX"

    return "/uufs/chpc.utah.edu/common/home/sdss50/software/git/sdss/sdsscore/main/%s/summary_files/%s/%s/confSummaryS-%i.parquet"%(site, confStr2, confStr, configID)


def get_confSummary(configID, site):
    # get conf summary S file (manually connect to fvc image later based on timestamps)
    cpf = confSummary_path(configID, site)

    cf = pandas.read_parquet(cpf)
    cf["configID"] = configID
    cf["positionerID"] = cf.positionerId
    keep = ["standard_boss", "standard_apogee", "science"]
    cf = cf[cf.category.isin(keep)]
    return cf


def spec_exposures(site, mjd):
    apPath, bossPath = spec_paths(site, mjd)

    expNum = []
    spectrograph = []
    dateObs = []  # tai mjd seconds
    expTime = []
    fieldID = []
    designID = []
    configID = []

    bossExps = glob.glob(bossPath + "/sdR-b1-*.fit.gz")
    for bossExp in bossExps:
        ff = fits.open(bossExp)
        if ff[0].header["FLAVOR"] != "science":
            continue

        expNum.append(int(bossExp.split("-")[-1].strip(".fit.gz")))
        dateObs.append(Time(ff[0].header["DATE-OBS"], scale="tai").mjd*24*60*60)
        expTime.append(ff[0].header["EXPTIME"])
        configID.append(ff[0].header["CONFID"])
        designID.append(ff[0].header["DESIGNID"])
        fieldID.append(ff[0].header["FIELDID"])
        spectrograph.append("BOSS")

    apExps = glob.glob(apPath + "/apR-a-*.apz")
    for apExp in apExps:
        ff = fits.open(apExp)
        if ff[1].header["EXPTYPE"] != "OBJECT":
            continue

        expNum.append(int(apExp.split("-")[-1].strip(".apz")))
        dateObs.append(Time(ff[1].header["DATE-OBS"], scale="tai").mjd*24*60*60)
        expTime.append(ff[1].header["EXPTIME"])
        configID.append(ff[1].header["CONFIGID"])
        designID.append(ff[1].header["DESIGNID"])
        fieldID.append(ff[1].header["FIELDID"])
        spectrograph.append("AP")

    df = pandas.DataFrame({
        "spectroExpNum": expNum,
        "spectrograph": spectrograph,
        "spectroDateObs": dateObs,
        "spectroExpTime": expTime,
        "fieldID": fieldID,
        "designID": designID,
        "configID": configID,
    })
    df["site"] = site
    df["mjd"] = mjd
    return df


def assoc_fimgs(spec_df):
    site = spec_df.site.iloc[0]
    mjd = spec_df.mjd.iloc[0]
    fvcExps = sorted(list(glob.glob(fvc_path(site,mjd)+"/proc*.fits")))
    fvcExpNum = []
    spectrograph = []
    spectroExpNum = []
    fvcDateObs = [] # tai mjd seconds

    # could multiprocess this bit
    imgTimes = []
    for fvcExp in fvcExps:
        # print("on gimg", gimgExp)
        ff = fits.open(fvcExp)
        _do = Time(ff[1].header["DATE-OBS"], scale="tai").mjd*24*60*60
        toks = fvcExp.split("/")[-1].split("-")
        _imgNum = int(toks[-1].strip(".fits"))
        imgTimes.append([_imgNum, _do])

    imgTimes = numpy.array(imgTimes)

    for idx, row in spec_df.iterrows():

        dt = imgTimes[:,1] - row.spectroDateObs
        keep = dt < 0
        # use last fvc image taken before spec exposure
        imgTime = imgTimes[keep][-1]

        fvcExpNum.append(int(imgTime[0]))
        spectrograph.append(row.spectrograph)
        spectroExpNum.append(row.spectroExpNum)
        fvcDateObs.append(imgTime[1])

    df = pandas.DataFrame({
        "fvcExpNum": fvcExpNum,
        "spectrograph": spectrograph,
        "spectroExpNum": spectroExpNum,
        "fvcDateObs": fvcDateObs,
    })

    df["mjd"] = mjd
    df["site"] = site

    return df


def assoc_one_gimg(gimgExp, spec_df):

    # print("assoc", gimgExp)

    ff = fits.open(gimgExp)
    _do = Time(ff[1].header["DATE-OBS"], scale="tai").mjd*24*60*60
    _ex = ff[1].header["EXPTIME"]
    toks = gimgExp.split("/")[-1].split("-")
    _gfaNum = int(toks[2].strip("gfa").strip("n").strip("s"))
    _imgNum = int(toks[-1].strip(".fits"))

    gfaNum = []
    gfaExpNum = []
    spectrograph = []
    spectroExpNum = []
    gfaDateObs = []
    gfaExpTime = []

    for idx, row in spec_df.iterrows():
        if (_do > row.spectroDateObs) and ((_do+_ex)<(row.spectroDateObs+row.spectroExpTime)):
            gfaNum.append(_gfaNum)
            gfaExpNum.append(_imgNum)
            spectrograph.append(row.spectrograph)
            spectroExpNum.append(row.spectroExpNum)
            gfaDateObs.append(_do)
            gfaExpTime.append(_ex)
    if len(gfaNum) == 0:
        return pandas.DataFrame()

    df = pandas.DataFrame({
        "gfaNum": gfaNum,
        "gfaExpNum": gfaExpNum,
        "spectrograph": spectrograph,
        "spectroExpNum": spectroExpNum,
        "gfaDateObs": gfaDateObs,
        "gfaExpTime": gfaExpTime,
    })

    return df


def assoc_gimgs(spec_df):
    site = spec_df.site.iloc[0]
    mjd = spec_df.mjd.iloc[0]
    gimgExps = glob.glob(gfa_path(site, mjd)+"/proc*.fits")
    # gfaNum = []
    # gfaExpNum = []
    # spectrograph = []
    # spectroExpNum = []
    # gfaDateObs = [] # tai mjd seconds
    # gfaExpTime = []

    # could multiprocess this bit
    fo = partial(assoc_one_gimg, spec_df=spec_df)
    p = Pool(CORES)
    df = pandas.concat(p.map(fo, gimgExps))
    # outList = [x for x in outList if x is not None]

    # df = pandas.DataFrame({
    #     "gfaNum": [int(x[0]) for x in outList],
    #     "gfaExpNum": [int(x[1]) for x in outList],
    #     "spectrograph": [str(x[2]) for x in outList],
    #     "spectroExpNum": [int(x[3]) for x in outList],
    #     "gfaDateObs": [float(x[4]) for x in outList],
    #     "gfaExpTime": [float(x[5]) for x in outList]
    # })

    # df = pandas.concat(dfList)
    # for gimgExp in gimgExps:
    #     # print("on gimg", gimgExp)
    #     ff = fits.open(gimgExp)
    #     _do = Time(ff[1].header["DATE-OBS"], scale="tai").mjd*24*60*60
    #     _ex = ff[1].header["EXPTIME"]
    #     toks = gimgExp.split("/")[-1].split("-")
    #     _gfaNum = int(toks[2].strip("gfa").strip("n").strip("s"))
    #     _imgNum = int(toks[-1].strip(".fits"))
    #     for idx, row in spec_df.iterrows():

    #         if (_do > row.spectroDateObs) and ((_do+_ex)<(row.spectroDateObs+row.spectroExpTime)):
    #             gfaNum.append(_gfaNum)
    #             gfaExpNum.append(_imgNum)
    #             spectrograph.append(row.spectrograph)
    #             spectroExpNum.append(row.spectroExpNum)
    #             gfaDateObs.append(_do)
    #             gfaExpTime.append(_ex)

    # df = pandas.DataFrame({
    #     "gfaNum": gfaNum,
    #     "gfaExpNum": gfaExpNum,
    #     "spectrograph": spectrograph,
    #     "spectroExpNum": spectroExpNum,
    #     "gfaDateObs": gfaDateObs,
    #     "gfaExpTime": gfaExpTime
    # })

    df["mjd"] = mjd
    df["site"] = site

    return df


def reproc_one_gfa(x):
    site, mjd, imgNum = x

    gaia_connection_string = "postgresql://sdss_user@operations.sdss.org/sdss5db"
    gaia_connection_table = "catalogdb.gaia_dr2_source"


    print("processing mjd=%i gimg=%i"%(mjd,imgNum))
    imgNumStr = str(imgNum).zfill(4)

    imgs = glob.glob(gfa_path(site, mjd)+"/proc-gimg*-%s.fits"%imgNumStr)
    sp = None
    for img in imgs:
        ff = fits.open(img)
        if sp is None:
            sp = SolvePointing(
                raCen=ff[1].header["RAFIELD"],
                decCen=ff[1].header["DECFIELD"],
                paCen=ff[1].header["FIELDPA"],
                offset_ra=ff[1].header["AOFFRA"],
                offset_dec=ff[1].header["AOFFDEC"],
                offset_pa=ff[1].header["AOFFPA"],
                db_conn_st=gaia_connection_string,
                db_tab_name=gaia_connection_table
            )
        wcs = None
        if ff[1].header["SOLVED"]:
            wcs = WCS(ff[1].header)
            # field could be solved but not every
            # gfa has a wcs
            if "CTYPE1" not in wcs.to_header():
                wcs = None
        sp.add_gimg(
            img,
            Table(ff["CENTROIDS"].data).to_pandas(),
            wcs,
            ff[1].header["GAIN"]
        )
        ff.close()

    # print("n wcs", len(sp.gfaWCS))
    if len(sp.gfaWCS) < 2:
        # skip need at least 2 wcs solns for
        # coordio solve
        print("skipping gimg with < 2 wcs solns", imgNum)
        return None
    try:
        sp.solve()
    except Exception as e:
        print("skipping gimg (solve failed)", site, mjd, imgNum)
        print(e)
        return None

    dfList = []
    for img in imgs:
        ff = fits.open(img)
        toks = img.split("-")
        offra = ff[1].header["OFFRA"]
        offdec = ff[1].header["OFFDEC"]
        offpa = ff[1].header["AOFFPA"]
        imgNum = int(toks[-1].strip(".fits"))
        gfaNum = int(toks[-2].strip("gfa").strip("s").strip("n"))

        # table has zps for all gfas
        t = sp.matchedSources[sp.matchedSources.gfaNum == gfaNum].reset_index(drop=True)

        t["gfaExpNum"] = imgNum
        t["mjd"] = mjd
        t["configID"] = ff[1].header["CONFIGID"]
        t["site"] = site
        t["offra"] = offra
        t["offdec"] = offdec
        t["offpa"] = offpa
        t["file_path"] = img
        t["gfaDateObs"] = ff[1].header["DATE-OBS"]
        t["gfaExpTime"] = ff[1].header["EXPTIMEN"]
        t["guideFWHM"] = ff[1].header["FWHM"]
        t["guideFWHMFit"] = ff[1].header["FWHMFIT"]

        t["SOL_RA"] = sp.raCenMeas
        t["SOL_DEC"] = sp.decCenMeas
        t["SOL_PA"] = sp.paCenMeas
        t["SOL_SCL"] = sp.scaleMeas
        t["SOL_ALT"] = sp.altCenMeas
        t["SOL_AZ"] = sp.azCenMeas
        t["SOLVMODE"] = "coordio-reproc"

        t["guideErrRA"] = sp.delta_ra
        t["guideErrDec"] = sp.delta_dec
        t["guideErrRot"] = sp.delta_rot
        t["guideRMS"] = sp.guide_rms
        t["guideFitRMS"] = sp.fit_rms

        ff.close()
        dfList.append(t)

    return pandas.concat(dfList)


def reproc_one_fvc(x):
    site, mjd, centType, imgNum = x
    imgNumStr = str(imgNum).zfill(4)
    imgPath = glob.glob(fvc_path(site, mjd) + "/proc-fimg*-%s.fits"%imgNumStr)[0]
    ff = fits.open(imgPath)

    # at some point after mjd 60700 something changed in astropy
    # which lost some usual hdu extensions
    # rebuild the POSANGLES table from the POSITIONERTABLEMEAS table
    tt = Table(ff["POSITIONERTABLEMEAS"].data).to_pandas()
    tt = tt[["positionerID", "alphaReport", "betaReport"]]

    print("reprocessing fvc image", imgPath)
    pt = calibration.positionerTable.reset_index()
    wc = calibration.wokCoords.reset_index()
    fc = calibration.fiducialCoords.reset_index()
    if site.lower() == "lco":
        _fvct = FVCTransformLCO
        pt = pt[pt.site == "LCO"]
        wc = wc[wc.site == "LCO"]
        fc = fc[fc.site == "LCO"]
    else:
        _fvct = FVCTransformAPO
        pt = pt[pt.site == "APO"]
        wc = wc[wc.site == "APO"]
        fc = fc[fc.site == "APO"]

    fvct = _fvct(
        ff[1].data,
        tt,
        ff[1].header["IPA"],
        positionerTable=pt,
        wokCoords=wc,
        fiducialCoords=fc,
    )
    fvct.extractCentroids()
    fvct.fit(centType=centType)
    ptm = fvct.positionerTableMeas.copy()

    for col in ["level_0", "index"]:
        ptm.drop(col, axis=1, inplace=True)

    ptm["designID"] = ff[1].header["DESIGNID"]
    ptm["mjd"] = mjd
    ptm["fvcExpNum"] = imgNum
    ptm["fvcRot"] = ff[1].header["FVC_ROT"]
    ptm["fvcScale"] = ff[1].header["FVC_SCL"]
    ptm["fvcTransX"] = ff[1].header["FVC_TRAX"]
    ptm["fvcTransY"] = ff[1].header["FVC_TRAY"]
    ptm["fvcIPA"] = ff[1].header["IPA"]

    ff.close()
    return ptm


def pred_obj_fluxes(x, df_spec, df_conf, df_fvc, df_fvc_sol, df_gimg, df_gimg_sol, reproc=False):

    spectroExpNum, spectrograph, site, configID, mjd = x

    mjd_dir = "/uufs/chpc.utah.edu/common/home/u0449727/work/flux/%i"%mjd
    out_file_path = mjd_dir + "/flux_%s_%s_%i.parquet"%(site, spectrograph, spectroExpNum)
    if reproc is False:
        if os.path.exists(out_file_path):
            return

    df_spec = df_spec[df_spec.spectroExpNum == spectroExpNum]
    df_spec = df_spec[df_spec.spectrograph == spectrograph]

    df_gimg = df_gimg[df_gimg.spectrograph == spectrograph]
    df_gimg = df_gimg[df_gimg.spectroExpNum == spectroExpNum].reset_index(drop=True)
    gfaExpNums = sorted(list(set(df_gimg.gfaExpNum)))

    df_fvc = df_fvc[df_fvc.spectrograph == spectrograph]
    df_fvc = df_fvc[df_fvc.spectroExpNum == spectroExpNum].reset_index(drop=True)

    df_fvc_sol = df_fvc_sol[df_fvc_sol.fvcExpNum == df_fvc.fvcExpNum.iloc[0]].reset_index(drop=True)

    # coordinates to compute
    df_conf = df_conf[df_conf.configID == configID]

    if spectrograph == "AP":
        wlrange = numpy.linspace(1.5 * 10000, 1.7 * 10000, 10)
        wl = "Apogee"
        df_conf = df_conf[df_conf.fiberType == "APOGEE"].reset_index(drop=True)
        df_fvc_sol["xWokMeas"] = df_fvc_sol.xWokMeasAPOGEE.to_numpy()
        df_fvc_sol["yWokMeas"] = df_fvc_sol.yWokMeasAPOGEE.to_numpy()
    else:
        wlrange = numpy.linspace(2500, 12000, 50)  # angstroms
        wl = "Boss"
        df_conf = df_conf[df_conf.fiberType == "BOSS"].reset_index(drop=True)
        df_fvc_sol["xWokMeas"] = df_fvc_sol.xWokMeasBOSS.to_numpy()
        df_fvc_sol["yWokMeas"] = df_fvc_sol.yWokMeasBOSS.to_numpy()

    df_conf = df_conf.merge(df_fvc_sol[["positionerID", "xWokMeas", "yWokMeas"]], on="positionerID")

    ra = df_conf.racat.to_numpy()
    dec = df_conf.deccat.to_numpy()
    pmra = df_conf.pmra.to_numpy()
    pmdec = df_conf.pmdec.to_numpy()
    px = df_conf.parallax.to_numpy()
    _c = df_conf.coord_epoch.to_numpy()
    coord_epoch = Time(_c, format="jyear", scale="tai")
    xWokMeas = df_conf.xWokMeas.to_numpy()
    yWokMeas = df_conf.yWokMeas.to_numpy()

    # plate scale in mm per arcsec for
    plate_scale = PLATE_SCALE[site.upper()] / 3600

    dfList = []
    nGFASolved = 0
    for gfaExpNum in gfaExpNums:
        # print("processing gfa", gfaExpNum)
        _gimg_sol = df_gimg_sol[df_gimg_sol.gfaExpNum == gfaExpNum]
        if len(_gimg_sol) == 0:
            # no guider solution (perhaps bad weather?)
            continue
        nGFASolved += 1
        # gfas 1-6 should all have same exposure start time to a
        # fraction of a second...
        _gimg_exptime = _gimg_sol.gfaExpTime.iloc[0]
        tobs = Time(_gimg_sol.gfaDateObs.iloc[0], scale="tai")
        tobsmid = tobs + TimeDelta(_gimg_exptime/2, format="sec")
        raCen = _gimg_sol.SOL_RA.iloc[0]
        decCen = _gimg_sol.SOL_DEC.iloc[0]
        paCen = _gimg_sol.SOL_PA.iloc[0] + _gimg_sol.offpa.iloc[0]/3600.
        focScale = _gimg_sol.SOL_SCL.iloc[0]

        zpDict = {
            1: {"nstars": 0, "zp": numpy.nan},
            2: {"nstars": 0, "zp": numpy.nan},
            3: {"nstars": 0, "zp": numpy.nan},
            4: {"nstars": 0, "zp": numpy.nan},
            5: {"nstars": 0, "zp": numpy.nan},
            6: {"nstars": 0, "zp": numpy.nan}

        }
        for name, _g in _gimg_sol.groupby("gfaNum"):
            zpDict[name]["nstars"] = len(_g)
            zpDict[name]["zp"] = numpy.median(_g.zp)

        for darLambda in wlrange:
            # print("on dar", darLambda)
            xwok, ywok, fw, ha, pa = radec2wokxy(
                ra, dec, coord_epoch.jd, wl,
                raCen, decCen, paCen,
                site.upper(), tobsmid.jd, focScale,
                pmra, pmdec, px, darLambda=darLambda
            )

            fwhm_sky = _gimg_sol.guideFWHMFit.iloc[0]
            fwhm_wok = fwhm_sky * plate_scale
            sig_wok = fwhm_wok / 2.355  # conv fwhm to gaussian sigma
            amp = 1
            fluxOn = fractionalFlux(amp, sig_wok, 0, 0, 0, 0)
            fluxOff = []
            for ii in range(len(xWokMeas)):
                x = xwok[ii]
                y = ywok[ii]
                xm = xWokMeas[ii]
                ym = yWokMeas[ii]
                foff = fractionalFlux(amp, sig_wok, x, y, xm, ym)
                fluxOff.append(foff)

            temp = df_conf.copy().reset_index(drop=True)
            temp = temp[["positionerID"]]
            temp["fluxOn"] = fluxOn
            temp["fluxOff"] = fluxOff
            temp["xWokObjPredict"] = xwok
            temp["yWokObjPredict"] = ywok
            temp["xWokMeas"] = xWokMeas
            temp["yWokMeas"] = yWokMeas
            temp["fwhm_sky"] = fwhm_sky
            temp["sig_wok"] = sig_wok
            temp["lambda_grid"] = darLambda
            temp["gfaExpTime"] = _gimg_exptime
            temp["gfaExpNum"] = gfaExpNum
            temp["gfaDateObs"] = tobs.mjd*24*60*60

            for gfaNum, dd in zpDict.items():
                temp["gfa_%i_nstars"%gfaNum] = zpDict[gfaNum]["nstars"]
                temp["gfa_%i_r_zp"%gfaNum] = zpDict[gfaNum]["zp"]

            dfList.append(temp)

    if nGFASolved == 0:
        # no guider data at all, skip
        # write a message about it
        with open("failed_%s_%i_%s_%i.txt"%(site, configID, spectrograph, spectroExpNum), "w") as f:
            f.write("no gfa info.\n")
        return

    df = pandas.concat(dfList)
    df_m = df.groupby(["positionerID", "lambda_grid"]).mean().reset_index()

    df = df.merge(df_conf, on="positionerID")

    df["mjd"] = mjd
    df["spectrograph"] = spectrograph
    df["spectroExpNum"] = spectroExpNum
    df["spectroDateObs"] = df_spec.spectroDateObs.iloc[0]
    df["spectroExpTime"] = df_spec.spectroExpTime.iloc[0]
    df["minGfaExpNum"] = int(numpy.min(gfaExpNums))
    df["maxGfaExpNum"] = int(numpy.max(gfaExpNums))
    df["nGfaSolved"] = nGFASolved
    df["nGfaExposed"] = len(gfaExpNums)


    df_m = df_m.merge(df_conf, on="positionerID")

    df_m["mjd"] = mjd
    df_m["spectrograph"] = spectrograph
    df_m["spectroExpNum"] = spectroExpNum
    df_m["spectroDateObs"] = df_spec.spectroDateObs.iloc[0]
    df_m["spectroExpTime"] = df_spec.spectroExpTime.iloc[0]
    df_m["minGfaExpNum"] = int(numpy.min(gfaExpNums))
    df_m["maxGfaExpNum"] = int(numpy.max(gfaExpNums))
    df_m["nGfaSolved"] = nGFASolved
    df_m["nGfaExposed"] = len(gfaExpNums)



    # df_m = df_m.merge(df_conf, on="positionerID")

    # df_m["mjd"] = mjd
    # df_m["spectrograph"] = spectrograph
    # df_m["spectroExpNum"] = spectroExpNum
    # df_m["spectroDateObs"] = df_spec.spectroDateObs.iloc[0]
    # df_m["spectroExpTime"] = df_spec.spectroExpTime.iloc[0]
    # df_m["minGfaExpNum"] = int(numpy.min(gfaExpNums))
    # df_m["maxGfaExpNum"] = int(numpy.max(gfaExpNums))
    # df_m["nGfaSolved"] = nGFASolved
    # df_m["nGfaExposed"] = len(gfaExpNums)

    if not os.path.exists(mjd_dir):
        os.mkdir(mjd_dir)

    df_m.to_parquet(out_file_path)
    df.to_parquet(out_file_path.strip(".parquet") + "_dense.parquet")

    # import pdb; pdb.set_trace()


def one_mjd(site, mjd, reproc=True):
    # get science spectro exposures
    df_spec = spec_exposures(site, mjd)

    # remove short exposures (< 300 sec, somewhat arbitrary)
    # sometimes headers say science when they aren't
    # one apogee dither exp is 372 seconds...
    df_spec = df_spec[df_spec.spectroExpTime > 300]

    if len(df_spec) == 0:
        # no science exposures
        return

    # get configuration summary info
    # for each science exposure
    confIDs = list(set(df_spec.configID))
    df_conf = []
    for configID in confIDs:
        df_conf.append(get_confSummary(configID, site))
    df_conf = pandas.concat(df_conf)

    # associate fvc images with spec exposure
    # getting fvc image number from conf summary file is
    # not totally reliable because sometimes observers
    # take an fvc loop the next day with the old configuration loaded
    df_fvc = assoc_fimgs(df_spec)
    imgNums = list(set(df_fvc.fvcExpNum))

    # re-process fvc images to determine measured wok positions
    # imgNums = list(set(df_conf.fvcExpNum))
    reprocList = [[site, mjd, CENTTYPE, x] for x in imgNums]

    p = Pool(CORES)
    # import time; tstart=time.time()
    dfOut = p.map(reproc_one_fvc, reprocList)

    # dfOut = []
    # for rp in reprocList:
    #     dfOut.append(reproc_one_fvc(rp))

    df_fvc_sol = pandas.concat(dfOut)
    # print("fvc proc took", time.time()-tstart)

    # associate gimgs with science exposures
    # and re-fit gfa field info
    df_gimg = assoc_gimgs(df_spec)
    # import pdb; pdb.set_trace()

    imgNums = list(set(df_gimg.gfaExpNum))
    reprocList = [[site,mjd,x] for x in imgNums]
    p = Pool(CORES)
    import time; tstart=time.time()
    dfOut = p.map(reproc_one_gfa, reprocList)
    df_gimg_sol = pandas.concat([x for x in dfOut if x is not None])
    print("gfa proc took", time.time()-tstart)
    print("%i gfas failed to solve"%len([x for x in dfOut if x is None]))

    reprocList = df_spec[["spectroExpNum", "spectrograph", "site", "configID", "mjd"]].to_numpy()
    fo = partial(pred_obj_fluxes, df_spec=df_spec, df_conf=df_conf, df_fvc=df_fvc, df_fvc_sol=df_fvc_sol, df_gimg=df_gimg, df_gimg_sol=df_gimg_sol, reproc=reproc)
    p = Pool(CORES)
    # import time; tstart = time.time()
    p.map(fo, reprocList)


    # import pdb; pdb.set_trace()

    # for _r in reprocList:
    #     import time; tstart=time.time()
    #     df1 = pred_obj_fluxes(_r, df_conf, df_fvc, df_gimg, df_gimg_sol)
    #     print("one exp took", time.time()-tstart)
    #     import pdb; pdb.set_trace()


if __name__ == "__main__":
    site = "apo"
    # one_mjd(site, 60763)

    # mjdList = numpy.arange(60630, 60760, 2, dtype=int)
    # random sample
    # mjdList = list(numpy.arange(60676, 60760, 2, dtype=int)) + [60763]

    # # sample with boss redux mjds
    # mjdRedux = [60609,60558,60663,60636,60561,60693,60692,60557,60702,60728,60674,60701,60711,60699,60675,60668,60667,60675,60665,60646,60647,60707,60709,60664,60700,60702,60666,60725,60709,60676,60666,60665,60707,60708,60704,60662,60681,60712,60641,60640,60645,60638,60710,60707,60669,60709,60647,60711,60636,60729,60699,60702,60674,60671,60710,60709,60708,60707,60697,60675,60676,60670,60641,60639,60641,60707,60706,60637,60645,60639,60641,60678,60676,60640,60729,60645,60709,60667,60653,60641,60729,60728]

    # mjdNext = list(set(mjdRedux) - set(mjdList))


    # mjdNext = [60781]
    # mjdNext = list(set([
    #     60574,
    #     60575,
    #     60627,
    #     60634,
    #     60627,
    #     60634,
    #     60636,
    #     60634,
    #     60636,
    #     60634,
    #     60636,
    #     60657
    # ]))

    # RM fields
    # mjdNext = [60640, 60669, 60681, 60735, 60781, 60790]

    mjdNext = numpy.arange(60634, 60758+1)

    for mjd in mjdNext:
        print("on mjd", mjd)
        one_mjd(site, mjd)



