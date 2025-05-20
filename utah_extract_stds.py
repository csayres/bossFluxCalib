import glob
from multiprocessing import Pool
from astropy.io import fits
import pandas
from astropy.table import Table
import numpy
import os
import sys
from parseConfSummary import parseConfSummary
from coordio.transforms import FVCTransformAPO, FVCTransformLCO
from coordio.defaults import calibration
from astropy.time import Time, TimeDelta
from functools import partial
from coordio.guide import SolvePointing
from astropy.wcs import WCS
from coordio.utils import radec2wokxy
from pydl.pydlutils.trace import TraceSet, traceset2xy, xy2traceset
from scipy.interpolate import CubicSpline
import matplotlib.pyplot as plt

from findFiberCenter import fractionalFlux

import warnings
warnings.filterwarnings("ignore", message="Warning! Coordinate far off telescope optical axis conversion may be bogus")

# basepath = "/uufs/chpc.utah.edu/common/home/sdss50/sdsswork/bhm/boss/spectro/redux/v6_2_0/fields/112XXX/112361"
# basepath = "/uufs/chpc.utah.edu/common/home/sdss50/sdsswork/bhm/boss/spectro/redux/test/conor/dev/fields/112XXX/112361"
CENTTYPE = "flex"
CORES = 25


def bossStdFlux(filepath, basepath):
    spFrame = fits.open(filepath)
    toks = filepath.strip(".fits.gz").split("-")
    imgNumStr = toks[-1]
    cam = toks[-2]
    mjd = spFrame[0].header["MJD"]

    stdsPath = basepath + "/coordio/stds_%s_%s_%s.csv"%(str(mjd), cam, imgNumStr)
    if os.path.exists(stdsPath):
        print("skipping std star stuff")
        return


    stds = Table(spFrame['PLUGMAP'].data)
    stds = stds[["POSITIONERID", "HOLEID", "OBJTYPE", "CATALOGID", "SDSS_ID", "FIBERID", "ASSIGNED", "ON_TARGET", "VALID", "DECOLLIDED", "RACAT", "DECCAT", "PMRA", "PMDEC", "PARALLAX", "COORD_EPOCH"]].to_pandas()
    stds = stds[stds.OBJTYPE=="SPECTROPHOTO_STD"]

    stds["camera"] = cam
    stds["bossExpNum"] = int(imgNumStr)
    stds["configID"] = spFrame[0].header["CONFID"]
    stds["designID"] = spFrame[0].header["DESIGNID"]
    stds["fieldID"] = spFrame[0].header["FIELDID"]
    stds["dateObs"] = spFrame[0].header["DATE-OBS"]
    stds["bossExpTime"] = spFrame[0].header["EXPTIME"]
    stds["MJD"] = mjd

    stds.to_csv(stdsPath, index=False)


def _bossStdFlux(filepath, basepath, minMJD=None):
    spFluxcalib = fits.open(filepath)
    toks = filepath.strip(".fits.gz").split("-")
    imgNumStr = toks[-1]
    cam = toks[-2]


    tt = Table(spFluxcalib['STDSTARS'].data)

    stdsPath = basepath + "/coordio/stds_%s_%s_%s.csv"%(str(tt["MJD"][0]), cam, imgNumStr)
    if os.path.exists(stdsPath):
        print("skipping std star stuff")
        return

    if minMJD is not None:
        _mjd = tt["MJD"][0]
        if _mjd < minMJD:
            print("skipping MJD", _mjd)
            return
    # get fiberIDs for standard stars
    # with QGOOD == 1
    # tt = tt[tt["QGOOD"]==1]

    fname = basepath + "/spCFrame-%s-%s.fits"%(cam, imgNumStr)
    spCFrame = fits.open(fname)
    spCFrameFlux = spCFrame[0].data #[fid-1][:4111]

    fname = basepath + "/spFrame-%s-%s.fits.gz"%(cam, imgNumStr)
    spFrame = fits.open(fname)
    spFrameFlux = spFrame[0].data #[fid-1][:4111]
    _, _spframewl = traceset2xy(TraceSet(spFrame[3].data))

    # import pdb; pdb.set_trace()

    errs = []
    for idx in range(len(tt)):
        row = tt[idx]
        fid = row["FIBERID"]

        modelflux = row["MODELFLUX"]
        modelwl = numpy.around(row["LOGLAM"], 6)

        cflux = spCFrameFlux[fid-1] #[:4111]
        cframewl = numpy.around(spCFrame["WAVELENGTH"].data[fid-1], 6)#[:4111]

        spflux = spFrameFlux[fid-1]
        spframewl = numpy.around(_spframewl[fid-1], 6)

        # keep only non-zero measured fluxes
        keep = cflux != 0
        cflux = cflux[keep]
        cframewl = cframewl[keep]
        try:
            minwl = numpy.min(cframewl)
        except:
            print("failed", filepath)
            return

        maxwl = numpy.max(cframewl)


        ii = numpy.argmin(numpy.abs(modelwl-minwl))
        modelflux = modelflux[ii:ii+len(cframewl)]

        ii = numpy.argmin(numpy.abs(spframewl-minwl))
        spflux = spflux[ii:ii+len(cframewl)]


        specErr = modelflux/cflux
        errs.append(numpy.median(specErr))

        # save cflux, modelflux, and wl info for each fiber
        _arr = numpy.array([cframewl, spflux, modelflux, cflux])
        # numpy.save("data/fiber_%i_%s_%i.npy"%(fid, cam, int(imgNumStr)), _arr)


    stds = tt[["CATALOGID", "SDSS_ID", "MJD", "FIBERID", "QGOOD", "MODEL", "SN_MEDIAN"]].to_pandas()
    stds["specError"] = errs
    stds["camera"] = cam
    stds["bossExpNum"] = int(imgNumStr)
    stds["configID"] = spCFrame[0].header["CONFID"]
    stds["designID"] = spCFrame[0].header["DESIGNID"]
    stds["fieldID"] = spCFrame[0].header["FIELDID"]
    stds["dateObs"] = spCFrame[0].header["DATE-OBS"]
    stds["bossExpTime"] = spCFrame[0].header["EXPTIME"]
    stds["minwl"] = minwl
    stds["maxwl"] = maxwl

    # import pdb; pdb.set_trace()
    pmap = Table(spCFrame["PLUGMAP"].data)[["POSITIONERID", "HOLEID", "FIBERID", "ASSIGNED", "ON_TARGET", "VALID", "DECOLLIDED", "RACAT", "DECCAT", "PMRA", "PMDEC", "PARALLAX", "COORD_EPOCH"]].to_pandas()
    stds = stds.merge(pmap, on="FIBERID")

    stds.to_csv(stdsPath, index=False)


def getGFAImgs(basepath, site="apo"):
    gfaPath = basepath + "/coordio/gfa_img_list.csv"
    if os.path.exists(gfaPath):
        print("skipping gfa stuff")
        return
    # compile all boss measurements
    globstr = glob.glob(basepath + "/coordio/stds_*.csv")
    dfList = []
    for f in globstr:
        dfList.append(pandas.read_csv(f))

    stdDF = pandas.concat(dfList)
    keepConfigs = list(set(stdDF.configID))

    _mjd = []
    _gfaImgNum = []
    _configID = []
    _bossExpNum = []

    if site == "apo":
        camname = "gfa2n"
    else:
        camname = "gfa2s"
    for mjd, group in stdDF.groupby("MJD"):
        globstr = "/uufs/chpc.utah.edu/common/home/sdss50/sdsswork/data/gcam/%s/%i/proc-gimg-%s-*.fits"%(site, mjd, camname)
        for f in glob.glob(globstr):
            ff = fits.open(f)
            imgNum = int(f.strip(".fits").split("-")[-1])
            configID = ff[1].header["CONFIGID"]
            if configID in keepConfigs:
                # check that this gimg was during a science
                # exposure
                # _group = group[group.configID==configID]
                for bossExpNum, _group in group[group.configID==configID].groupby("bossExpNum"):
                    startBOSS = Time(_group.dateObs.iloc[0], scale="tai")
                    endBOSS = startBOSS + TimeDelta(_group.bossExpTime.iloc[0], format="sec")
                    startGFA = Time(ff[1].header["DATE-OBS"], scale="tai")
                    endGFA = startGFA + TimeDelta(ff[1].header["EXPTIME"], format="sec")

                    if startGFA > startBOSS and endGFA < endBOSS:
                        # only take gimgs wholly within a boss exp
                        _mjd.append(mjd)
                        _gfaImgNum.append(imgNum)
                        _configID.append(configID)
                        _bossExpNum.append(bossExpNum)

    gimgDF = pandas.DataFrame({
        "mjd": _mjd,
        "gfaImgNum": _gfaImgNum,
        "configID": _configID,
        "bossExpNum": _bossExpNum
    })

    gimgDF.to_csv(gfaPath, index=False)
    # import pdb; pdb.set_trace()


def getFVCData(basepath):
    # compile all boss measurements
    fvcPath = basepath + "/coordio/fvc_data.csv"
    if os.path.exists(fvcPath):
        print("skipping fvc stuff")
        return

    globstr = glob.glob(basepath + "/coordio/stds_*.csv")
    dfList = []
    for f in globstr:
        dfList.append(pandas.read_csv(f))

    stdDF = pandas.concat(dfList)
    confIDs = list(set(stdDF.configID))
    dfList = []
    for confID in confIDs:
        # look for most recent confsummaryF file (not every config gets a confF)
        # i think due to cloning designs
        _confID = confID
        while True:
            cpath = getConfSummPath(_confID, site="apo")
            if os.path.exists(cpath):
                break
            _confID = _confID - 1

        cf = parseConfSummary(cpath)
        fvcImgNum = cf.fvcImgNum.iloc[0]
        mjd = cf.mjd.iloc[0]

        ptm = getOneFVC(mjd, "apo", fvcImgNum)
        ptm["POSITIONERID"] = ptm.positionerID
        ptm["configID"] = confID
        ptm["fvcImgNum"] = fvcImgNum
        dfList.append(ptm)

    ptm = pandas.concat(dfList)
    ptm.to_csv(fvcPath, index=False)
    # import pdb; pdb.set_trace()


def getOneFVC(mjd, site, expNum):
    imgPath = getFVCPath(mjd, site, expNum)
    ff = fits.open(imgPath)


    print("reprocessing fvc image", imgPath)
    pt = calibration.positionerTable.reset_index()
    wc = calibration.wokCoords.reset_index()
    fc = calibration.fiducialCoords.reset_index()
    if site.lower()=="lco":
        _fvct = FVCTransformLCO
        pt = pt[pt.site=="LCO"]
        wc = wc[wc.site=="LCO"]
        fc = fc[fc.site=="LCO"]
    else:
        _fvct = FVCTransformAPO
        pt = pt[pt.site=="APO"]
        wc = wc[wc.site=="APO"]
        fc = fc[fc.site=="APO"]

    fvct = _fvct(
        ff[1].data,
        Table(ff["POSANGLES"].data).to_pandas(),
        ff[1].header["IPA"],
        positionerTable=pt,
        wokCoords=wc,
        fiducialCoords=fc,
    )
    fvct.extractCentroids()
    fvct.fit(centType=CENTTYPE)
    ptm = fvct.positionerTableMeas.copy()

    # fcm = fvct.fiducialCoordsMeas.copy()
    for col in ["level_0", "index"]:
        ptm.drop(col, axis=1, inplace=True)
        # fcm.drop(col, axis=1, inplace=True)

    # fcm["xWokMeasMetrology"] = fcm.xWokMeas
    # fcm["yWokMeasMetrology"] = fcm.yWokMeas
    # fcm["positionerID"] = -1
    # fcm["xWokReportMetrology"] = fcm.xWok
    # fcm["yWokReportMetrology"] = fcm.yWok

    # ptm = pandas.concat([ptm, fcm], axis=0)

    ptm["configID"] = ff[1].header["CONFIGID"]
    ptm["designID"] = ff[1].header["DESIGNID"]
    ptm["mjd"] = mjd
    ptm["fvcImgNum"] = expNum
    ptm["fvcRot"] = ff[1].header["FVC_ROT"]
    ptm["fvcScale"] = ff[1].header["FVC_SCL"]
    ptm["fvcTransX"] = ff[1].header["FVC_TRAX"]
    ptm["fvcTransY"] = ff[1].header["FVC_TRAY"]
    ptm["fvcIPA"] = ff[1].header["IPA"]
    if site.lower() == "apo":
        ptm["fvcALT"] = ff[1].header["ALT"]
        ptm["fvcAZ"] = ff[1].header["AZ"]

    # import pdb; pdb.set_trace()
    ff.close()
    return ptm


def getConfSummPath(configID, site):
    site = site.lower()

    confStr = str(configID).zfill(6)[:-2] + "XX"
    confStr2 = str(configID).zfill(6)[:-3] + "XXX"

    confPath = "/uufs/chpc.utah.edu/common/home/sdss50/software/git/sdss/sdsscore/main/%s/summary_files/%s/%s/confSummaryF-%i.par"%(site, confStr2, confStr, configID)

    return confPath


def getFVCPath(mjd, site, imgNum):
    site = site.lower()
    imgNumStr = str(imgNum).zfill(4)
    if site == "apo":
        camname = "fvc1n"
    else:
        camname = "fvc1s"
    fvcPath = "/uufs/chpc.utah.edu/common/home/sdss50/sdsswork/data/fcam/%s/%i/proc-fimg-%s-%s.fits"%(site, mjd, camname, imgNumStr)
    return fvcPath


def getGFAFiles(mjd, site="apo", imgNum=None):
    site = site.lower()
    if imgNum is None:
        imgNumStr = ""
    else:
        imgNumStr = "-" + str(int(imgNum)).zfill(4)

    glbstr = "/uufs/chpc.utah.edu/common/home/sdss50/sdsswork/data/gcam/%s/%i/proc*%s.fits"%(site,mjd,imgNumStr)

    return glob.glob(glbstr)


def reprocessGimgs(basepath, site="apo"):
    gfaPath = basepath + "/coordio/gfa_img_data.csv"
    if os.path.exists(gfaPath):
        print("skipping gimg reproc")
        return

    gimgNums = pandas.read_csv(basepath + "/coordio/gfa_img_list.csv")
    mjdImgNums = gimgNums[["mjd", "gfaImgNum"]].to_numpy()

    # drop camera column it's reduntant with gfaNum
    # and conflicts with boss camera columns

    # dfGFA.to_csv("dither_gfa_%s_%i.csv"%(site,mjd))
    # _dfList = []
    # for ii in mjdImgNums:
    #     _dfList.append(procOneGFA(ii, site))

    p = Pool(CORES)
    fo = partial(procOneGFA, site=site)
    _dfList = p.map(fo, mjdImgNums)

    # remove None's
    dfList = [x for x in _dfList if x is not None]


    dfGFA = pandas.concat(dfList)
    dfGFA = dfGFA.drop("camera", axis=1)
    # print("len dfGFA", len(dfGFA))
    dfGFA = dfGFA.merge(gimgNums, on=["mjd", "configID", "gfaImgNum"])
    # print("len dfGFA", len(dfGFA))
    dfGFA.to_csv(gfaPath, index=False)


def procOneGFA(mjdImgNum, site):
    gaia_connection_string = "postgresql://sdss_user@operations.sdss.org/sdss5db"
    gaia_connection_table = "catalogdb.gaia_dr2_source"

    mjd = mjdImgNum[0]
    imgNum = mjdImgNum[1]

    print("processing mjd=%i gimg=%i"%(mjd,imgNum))
    imgs = getGFAFiles(mjd,site,imgNum)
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
        imgNum = int(toks[-1].strip(".fits"))

        offpa = ff[1].header["AOFFPA"]

        if site == "apo":
            gfaNum = int(toks[-2].strip("gfa").strip("n"))
        else:
            gfaNum = int(toks[-2].strip("gfa").strip("s"))

        # table has zps for all gfas
        t = sp.matchedSources[sp.matchedSources.gfaNum == gfaNum].reset_index(drop=True)
        t["gfaImgNum"] = imgNum
        t["mjd"] = mjd
        t["configID"] = ff[1].header["CONFIGID"]
        t["offra"] = offra
        t["offdec"] = offdec
        t["offpa"] = offpa
        # t["bossExpNum"] = -999
        t["file_path"] = img
        t["gfaDateObs"] = ff[1].header["DATE-OBS"]
        t["gfaExptime"] = ff[1].header["EXPTIMEN"]
        t["guideFWHM"] = ff[1].header["FWHM"]
        t["offpa"] = ff[1].header["AOFFPA"]

        # import pdb; pdb.set_trace()


        t["taiMid"] = sp.obsTimeRef.mjd * 24 * 60 * 60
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


        # t["FWHM_FIT"] = ff[1].header["FWHM_FIT"]
        ff.close()
        dfList.append(t)

    return pandas.concat(dfList)



def predWokPosOne(bossExpNum, basepath, site="apo"):
    print("processing boss exp", bossExpNum)
    srcPredPath = basepath + "/coordio/boss_source_predict_%i.csv"%bossExpNum
    if os.path.exists(srcPredPath):
        print("skipping wok predictions")
        return


    globstr = glob.glob(basepath + "/coordio/stds_*.csv")
    dfList = []
    for f in globstr:
        dfList.append(pandas.read_csv(f))

    stdDF = pandas.concat(dfList)
    group1 = stdDF[stdDF.bossExpNum == bossExpNum]
    # only use b1 so we don't waste time double computing the
    # same thing for r1
    group1 = group1[group1.camera == "b1"]
    group1 = group1.drop("camera", axis=1)

    gfaDF = pandas.read_csv(basepath + "/coordio/gfa_img_data.csv")
    # just use gfa # 5 (its focus is closest to boss fibers at apo)
    gfaDF = gfaDF[gfaDF.gfaNum==5]
    _gfaDF = gfaDF[gfaDF.bossExpNum==bossExpNum]

    fvcDF = pandas.read_csv(basepath + "/coordio/fvc_data.csv")
    fvcDF = fvcDF[fvcDF.configID==group1.configID.iloc[0]]


    wlrange = numpy.linspace(2500, 12000, 300) # angstroms

    dfList = []
    for gfaImgNum, group2 in _gfaDF.groupby("gfaImgNum"):
        # import pdb; pdb.set_trace()
        # import time; tstart = time.time()
        tobs = Time(group2.gfaDateObs.iloc[0], scale="tai")
        tobs += TimeDelta(group2.gfaExptime.iloc[0]/2, format="sec")
        ra = group1.RACAT.to_numpy()
        dec = group1.DECCAT.to_numpy()
        pmra = group1.PMRA.to_numpy()
        pmdec = group1.PMDEC.to_numpy()
        px = group1.PARALLAX.to_numpy()
        _c = group1.COORD_EPOCH.to_numpy()
        print("diff coord epocs", set(_c))
        coord_epoch = Time(_c, format="jyear", scale="tai")
        # import pdb; pdb.set_trace()
        raCen = group2.SOL_RA.iloc[0]
        decCen = group2.SOL_DEC.iloc[0]
        paCen = group2.SOL_PA.iloc[0] + group2.offpa.iloc[0]/3600.
        focScale = group2.SOL_SCL.iloc[0]
        for darLambda in wlrange:
            # darLambda = None
            # for simplicity use GFA wl for telescope
            # radial distortion
            wl = "GFA"

            xwok, ywok, fw, ha, pa = radec2wokxy(
                ra, dec, coord_epoch.jd, wl,
                raCen, decCen, paCen,
                site.upper(), tobs.jd, focScale,
                pmra, pmdec, px, darLambda=darLambda
            )

            temp = group1.copy().reset_index(drop=True)
            temp["xWokStarPredict"] = xwok
            temp["yWokStarPredict"] = ywok
            temp["lambda_eff"] = darLambda
            temp["gfaExptime"] = group2.gfaExptime.iloc[0]
            temp["gfaImgNum"] = group2.gfaImgNum.iloc[0]

            offFlux = []
            bestFlux = []

            gaussSigma = (numpy.median(group2.x2) + numpy.median(group2.y2))/2.
            gaussSigma = numpy.sqrt(gaussSigma) * 13.5 / 1000 # mm
            _offFlux = []
            _bestFlux = []
            _xWokFiberMeas = []
            _yWokFiberMeas = []
            _xWokFiberReport = []
            _yWokFiberReport = []
            for x,y,positionerID in zip(xwok, ywok, group1.POSITIONERID.to_numpy()):
                amp = 1
                _fvcDF = fvcDF[fvcDF.positionerID==positionerID]
                xWokFiberMeas = _fvcDF.xWokMeasBOSS.iloc[0]
                yWokFiberMeas = _fvcDF.yWokMeasBOSS.iloc[0]
                xWokFiberReport = _fvcDF.xWokReportBOSS.iloc[0]
                yWokFiberReport = _fvcDF.yWokReportBOSS.iloc[0]
                fOn = fractionalFlux(amp, gaussSigma,x,y,x,y) # no fiber position err
                fOff = fractionalFlux(amp, gaussSigma,x,y,xWokFiberMeas,yWokFiberMeas) # no fiber position err

                _offFlux.append(fOff)
                _bestFlux.append(fOn)
                _xWokFiberMeas.append(xWokFiberMeas)
                _yWokFiberMeas.append(yWokFiberMeas)
                _xWokFiberReport.append(xWokFiberReport)
                _yWokFiberReport.append(yWokFiberReport)
                # integrate flux in fiber based on measured seeing and fiber to star
                # displacement

            temp["offFlux"] = _offFlux
            temp["bestFlux"] = _bestFlux

            temp["xWokFiberMeas"] = _xWokFiberMeas
            temp["yWokFiberMeas"] = _yWokFiberMeas
            temp["xWokFiberReport"] = _xWokFiberReport
            temp["yWokFiberReport"] = _yWokFiberReport
            # import pdb; pdb.set_trace()
            # _fvcDF = fvcDF[(fvcDF.configID==_dfPred.configID.iloc[0]) & (fvcDF.positionerID==positionerID)]

            dfList.append(temp)

    # gfaExpNums = list(set(_gfaDF.gfaImgNum))
    # fo = partial(predWokPosOneGFA, bossExpNum=bossExpNum, basepath=basepath, site=site)
    # p = Pool(CORES)
    # dfList = p.map(fo, gfaExpNums)

    df = pandas.concat(dfList)
    df.to_csv(srcPredPath, index=False)


def predWokPos(basepath, site="apo"):
    # compile all boss measurements
    globstr = glob.glob(basepath + "/coordio/stds_*.csv")
    dfList = []
    for f in globstr:
        dfList.append(pandas.read_csv(f))

    stdDF = pandas.concat(dfList)
    bossExpNums = list(set(stdDF.bossExpNum))

    fo = partial(predWokPosOne, basepath=basepath, site=site)

    # for bossExpNum in bossExpNums:
    #     fo(bossExpNum)

    p = Pool(CORES)
    p.map(fo, bossExpNums)


def alterSpFrames(basepath):

    fileglob = glob.glob(basepath + "/spFrame*.fits.gz")
    for f in fileglob:
        ff = fits.open(f, memmap=False)
        bossExpNum = ff[0].header["EXPOSURE"]
        csvpath = basepath + "/coordio/boss_source_predict_%i.csv"%bossExpNum
        if not os.path.exists(csvpath):
            ff.close()
            continue

        cam = "r1"
        if "b1" in f:
            cam = "b1"
        pngPath = basepath + "/coordio/exp_%i_%s.png"%(bossExpNum,cam)
        if os.path.exists(pngPath):
            ff.close()
            continue



        df = pandas.read_csv(csvpath)
        spFrameFlux = ff[0].data #[fid-1][:4111]
        _, _spframewl = traceset2xy(TraceSet(ff[3].data))
        spframewl = 10**_spframewl # convert to ang

        # trim effective lambdas to just include min and max
        # wavelengths modeled
        minwl = numpy.min(spframewl)
        maxwl = numpy.max(spframewl)
        df = df[(df.lambda_eff > (minwl-100)) & (df.lambda_eff < (maxwl+100))]
        # df = df[df.lambda_eff < (minwl+100)]
        # print("minmax", minwl, maxwl)
        # compute fractional flux due to fiber position error
        # and make the average flux correction = 1 over all fibers
        fluxFrac = df.offFlux / df.bestFlux
        # replace = fluxFrac == 0
        # fluxFrac[replace] = 1e-6
        # mf = numpy.median(fluxFrac)
        # if mf == 0:
        #     continue
        # print("median flux", mf)
        # import pdb; pdb.set_trace()
        # fluxFrac = fluxFrac #/ mf #df.fluxFrac #+ (1 - mf)
        # fluxFrac = numpy.nan_to_num(fluxFrac)
        # print(numpy.sum(fluxFrac), mf)

        df["fluxFrac"] = fluxFrac

        # import pdb; pdb.set_trace()

        # dfm = df[["lambda_eff", "FIBERID", "fluxFrac"]]
        # dfm = dfm.groupby(["lambda_eff", "FIBERID"]).median().reset_index()

        # plt.figure(figsize=(8,8))
        # for n, g in dfm.groupby("FIBERID"):
        #     if numpy.sum(g.fluxFrac.to_numpy())==0:
        #         continue
        #     plt.plot(g.lambda_eff, g.fluxFrac, '-k', alpha=0.5, lw=1)
        #     # print("flux sum", numpy.sum(g.fluxFrac))

        # cam = "r1"
        # if "b1" in f:
        #     cam = "b1"
        # plt.savefig("exp_%i_%s.png"%(bossExpNum,cam))

        # find the "median" guider exposure and just use that one
        dfm = df[["gfaImgNum", "fluxFrac", "lambda_eff", "FIBERID", "offFlux", "bestFlux"]]
        dfm = dfm.groupby(["FIBERID", "lambda_eff"]).sum().reset_index()
        dfm["fluxFrac"] = dfm.offFlux / dfm.bestFlux

        plt.figure(figsize=(8,8))
        for n, g in dfm.groupby("FIBERID"):
            plt.plot(g.lambda_eff, g.fluxFrac, '-k', alpha=0.5, lw=1)
            # print("flux sum", numpy.sum(g.fluxFrac))
        plt.savefig(pngPath)

        plt.figure(figsize=(8,8))
        for n, g in dfm.groupby("FIBERID"):
            plt.plot(g.lambda_eff, g.offFlux, '-k', alpha=0.5, lw=1)
            # print("flux sum", numpy.sum(g.fluxFrac))
        plt.savefig(basepath + "/coordio/offFlux_%i_%s.png"%(bossExpNum,cam))

        plt.figure(figsize=(8,8))
        for n, g in dfm.groupby("FIBERID"):
            plt.plot(g.lambda_eff, g.bestFlux, '-k', alpha=0.5, lw=1)
            # print("flux sum", numpy.sum(g.fluxFrac))
        plt.savefig(basepath + "/coordio/bestFlux_%i_%s.png"%(bossExpNum,cam))


        plt.close("all")


        # plt.figure(figsize=(8,8))
        for n, g in dfm.groupby("FIBERID"):

            fflux = spFrameFlux[n-1]
            fwl = spframewl[n-1]

            gsub = g.sort_values("lambda_eff")

            if numpy.sum(gsub.offFlux) == 0:
                idx = numpy.argwhere(ff["PLUGMAP"].data["FIBERID"]==n)[0][0]
                ff["PLUGMAP"].data["BADSTDMASK"][idx] = 1
                continue

            cs = CubicSpline(gsub.lambda_eff.to_numpy(), gsub.fluxFrac.to_numpy())

            fluxFracInterp = cs(fwl)
            # replace = fluxFracInterp == 0
            # fluxFracInterp[replace] = 1e-6
            fflux = fflux / fluxFracInterp
            fflux = numpy.nan_to_num(fflux, posinf=0, neginf=0)
            # print("flux sum", numpy.sum(fflux))
            # note sum summed flux is negative sometimes?
            spFrameFlux[n-1] = fflux

        # plt.savefig("interp_%i_%s.png"%(bossExpNum,cam))
        print("writing data")
        ff[0].data = spFrameFlux
        ff.writeto(f, output_verify="ignore", overwrite=True)
        ff.close()


if __name__ == "__main__":

    basepath = sys.argv[1]
    print("begin processing", basepath)
    # import time; tstart=time.time()
    if not os.path.exists(basepath + "/coordio"):
        os.mkdir(basepath + "/coordio")
    # fileglob = glob.glob(basepath + "/spFluxcalib*.fits.gz")

    fileglob = glob.glob(basepath + "/spFrame*.fits.gz")

    p = Pool(CORES)
    fo = partial(bossStdFlux, basepath=basepath)
    p.map(fo, fileglob)

    # for f in fileglob:
    #     bossStdFlux(f, basepath)

    # print("getting fvc data")
    getFVCData(basepath=basepath)
    # # print("getting gcam data")
    getGFAImgs(basepath=basepath)
    reprocessGimgs(basepath=basepath)
    predWokPos(basepath=basepath)
    # print("full processing took", time.time()-tstart)

    alterSpFrames(basepath=basepath)
    print("done processing", basepath)



    ### junk below?
    # fvcDF = pandas.read_csv("data/fvc_data.csv")
    # # get fvc measured wok positions for all standard star boss fibers
    # fvcDF = fvcDF[["configID", "positionerID", "xWokMeasBOSS", "yWokMeasBOSS", "wokErrWarn", "wokErr"]]

    # stdDF = stdDF.merge(fvcDF, on=["configID", "positionerID"])


    # minwls = 10**stdDF[stdDF.camera == "b1"].minwl.to_numpy()
    # print("mins", numpy.mean(minwls), numpy.std(minwls))

    # maxwls = 10**stdDF.maxwl[stdDF.camera == "r1"].to_numpy()
    # print("maxs", numpy.mean(maxwls), numpy.std(maxwls))



    # gfaDF = pandas.read_csv("data/gfa_img_data.csv")
    # gfaDF.drop("Unnamed: 0", axis=1, inplace=True)

    # # just use one boss camera to find plugmap info
    # _stdDF = stdDF[stdDF.camera == "b1"]
    # dfList = []
    # for bossExpNum, group1 in _stdDF.groupby("bossExpNum"):
    #     print("processing bossExpNum", bossExpNum)
    #     _gfaDF = gfaDF[gfaDF.bossExpNum==bossExpNum]
    #     for gfaImgNum, group2 in _gfaDF.groupby("gfaImgNum"):
    #         # import pdb; pdb.set_trace()
    #         # import time; tstart = time.time()
    #         tobs = Time(group2.gfaDateObs.iloc[0], scale="tai")
    #         tobs += TimeDelta(group2.gfaExptime.iloc[0]/2, format="sec")
    #         ra = group1.RACAT.to_numpy()
    #         dec = group1.DECCAT.to_numpy()
    #         pmra = group1.PMRA.to_numpy()
    #         pmdec = group1.PMDEC.to_numpy()
    #         px = group1.PARALLAX.to_numpy()
    #         _c = group1.COORD_EPOCH.to_numpy()
    #         print("diff coord epocs", set(_c))
    #         coord_epoch = Time(_c, format="jyear", scale="tai")
    #         # import pdb; pdb.set_trace()
    #         raCen = group2.SOL_RA.iloc[0]
    #         decCen = group2.SOL_DEC.iloc[0]
    #         paCen = group2.SOL_PA.iloc[0] + group2.offpa.iloc[0]/3600.
    #         focScale = group2.SOL_SCL.iloc[0]
    #         for darLambda in wlrange:
    #             # darLambda = None
    #             # for simplicity use GFA wl for telescope
    #             # radial distortion
    #             wl = "GFA"

    #             xwok, ywok, fw, ha, pa = radec2wokxy(
    #                 ra, dec, coord_epoch.jd, wl,
    #                 raCen, decCen, paCen,
    #                 site.upper(), tobs.jd, focScale,
    #                 pmra, pmdec, px, darLambda=darLambda
    #             )

    #             temp = group1.copy().reset_index(drop=True)
    #             temp["xWokStarPredict"] = xwok
    #             temp["yWokStarPredict"] = ywok
    #             temp["lambda_eff"] = darLambda
    #             temp["gfaExptime"] = group2.gfaExptime.iloc[0]
    #             temp["gfaImgNum"] = group2.gfaImgNum.iloc[0]
    #             dfList.append(temp)

    #             # import pdb; pdb.set_trace()
    #         # import pdb; pdb.set_trace()




    # df = pandas.concat(dfList)

    # # for name, group in stdDF.groupby(["configID", "camera"])

