import glob
from astropy.io import fits
import pandas
import time
import matplotlib.pyplot as plt
import numpy
from astropy.table import Table
import numpy as np
from sparcl.client import SparclClient
from dl import queryClient as qc
import seaborn as sns

baseDir = "/uufs/chpc.utah.edu/common/home/sdss50/sdsswork/bhm/boss/spectro/redux/test/conor"
gaia_connection_string = "postgresql://sdss_user@operations.sdss.org/sdss5db"
db_tab_name = "catalogdb.gaia_dr3_xp_sampled_mean_spectrum"


def getData(subdir):
    dfList = []
    d1s = sorted(glob.glob(baseDir + "/%s/spectra/daily/full/*XXX"%subdir))
    for d1 in d1s:
        d2s = sorted(glob.glob(d1+"/*"))
        for d2 in d2s:
            d3s = sorted(glob.glob(d2+"/*"))
            for d3 in d3s:
                ffs = sorted(glob.glob(d3 + "/*.fits"))
                for f in ffs:
                    if "/112360/" not in f:
                        continue
                    # print("processing", f)
                    try:
                        ff = fits.open(f)
                    except:
                        print("failed to open file", f)
                        continue
                    objtype = ff[2].data["OBJTYPE"][0]
                    # print("objtype", objtype)
                    if "sky" in objtype.lower():
                        continue
                    elif "_std" in objtype.lower():
                        tt = "standard"
                    elif 'science' in objtype.lower():
                        tt = "science"
                    else:
                        continue

                    df = pandas.DataFrame({
                        "flux": ff[1].data["FLUX"],
                        "lambda": 10**ff[1].data["LOGLAM"],
                        "model": ff[1].data["MODEL"]
                    })
                    fiberids = ff[2].data["FIBERID_LIST"][0]
                    df["sdss_id"] = ff[2].data["SDSS_ID"][0]
                    df["gaia_id"] = str(ff[2].data["GAIA_ID"][0])
                    df["objtype"] = tt
                    df["dir"] = subdir
                    df["mjd"] = ff[2].data["MJD"][0]
                    df["field"] = ff[2].data["FIELD"][0]
                    df["gaia_g"] = ff[2].data["GAIA_G_MAG"][0]

                    for ii,pb in enumerate(["u","g","r","i","z"]):
                        if pb in ["u", "z"]:
                            continue
                        df["%s_calibflux"%pb] = ff[2].data["CALIBFLUX"][0][ii]
                        df["%s_synflux"%pb] = ff[2].data["SPECTROSYNFLUX"][0][ii]
                    dfList.append(df)
    df = pandas.concat(dfList)
    return df


client = SparclClient()
desi = Table.read('/uufs/chpc.utah.edu/common/home/u0449727/work/mwsall-pix-iron.fits', hdu=2)
gaia = Table.read('/uufs/chpc.utah.edu/common/home/u0449727/work/mwsall-pix-iron.fits', hdu=5)


def getDesi(gaia_id):
    _gaia_ids = [int(x) for x in [gaia_id]]
    idx_gaia = numpy.isin(gaia['SOURCE_ID'], _gaia_ids)
    tids = numpy.array(desi['TARGETID'][idx_gaia])
    foundgaia = gaia['SOURCE_ID'][idx_gaia]

    print("tids", tids)
    if len(tids) == 0:
        print("no desi")
        return None

    inc = ['flux', 'ivar', 'wavelength', 'specprimary', 'survey', 'program', 'targetid']
    res = client.retrieve_by_specid(specid_list = [int(tids[i]) for i in range(len(tids))],
                                    include = inc,
                                    dataset_list = ['DESI-DR1'])

    records = res.records

    ## Select the primary spectrum
    _records = []
    _ivars = []
    for record in records:
        if record.specprimary:
            _records.append(record)
            _ivars.append(numpy.mean(record.ivar))

    if len(_records) == 0:
        return None

    spec_primary = numpy.array([records[jj].specprimary for jj in range(len(records))])
    ti = numpy.array([records[jj].targetid for jj in range(len(records))])
    ivars = numpy.array([numpy.mean(records[jj].ivar) for jj in range(len(records))])
    amax = numpy.argmax(_ivars)

    lam_primary = _records[amax].wavelength
    flam_primary = _records[amax].flux
    return lam_primary, flam_primary


def makeHtml():
    html_lines = "<!DOCTYPE html>\n<html>\n<body>\n"
    html_lines += "<h1> RM Field 112360, MJDs: 60640 60669 60681 60735 60781 60790 </h2>\n"
    html_lines += "<h2> MJDs 60669 60681 were observed with known scale error </h2>\n"
    html_lines += "<p> Data reduced with branch bhm/conor of idlspec2d.  $BOSS_SPECTRO_REDUX/test/conor/dev_saved_one contains 'original reductions'.  $BOSS_SPECTRO_REDUX/test/conor/dev contains reductions with flux warping applied prior to flux calibration based on FVC + GFA images to account for fiber offsets/DAR/seeing/guide jitter, etc.</p>\n"
    html_lines += "<h2> Original spectrophotometric histograms for all standards all mjds </h2>\n"
    html_lines += "<p> Note: outliers are not shown, but are included in statistics (mean/std).  idlspec2d fits a gaussian to this, but I just report the stats. </p>\n"
    html_lines += '<div> <img src="hist_orig.png" alt="junk" width="600"> </div>\n'
    html_lines += "<h2> 'Flux-corrected' spectrophotometric histograms for all standards all mjds </h2>\n"
    html_lines += "<p> Note: outliers are not shown, but are included in statistics (mean/std).  idlspec2d fits a gaussian to this, but I just report the stats. </p>\n"
    html_lines += '<div> <img src="hist_corrected.png" alt="junk" width="600"> </div>\n'
    html_lines += "<h2> Original spectrophotometric distributions for all standards as a function of mjd </h2>\n"
    html_lines += '<div> <img src="mjd_orig.png" alt="junk" width="600"> </div>\n'
    html_lines += "<h2> 'Flux-corrected' spectrophotometric distributions for all standards as a function of mjd </h2>\n"
    html_lines += '<div> <img src="mjd_corrected.png" alt="junk" width="600"> </div>\n'

    html_lines += "<h2> Plots for all standards </h2>\n<p> Orange: BOSS spectra from MJDs 60669 or 60681 (known scale error).  Blue: All other BOSS spectra.  Black-dashed: DESI spectra (if exists). Top panel shows original fluxes, Bottom panel shows 'corrected fluxes'.</p>\n"

    html_lines += "<table>\n"
    imgs = sorted(list(glob.glob(baseDir + "/plots/quad_standard*.png")))
    for img in imgs:
        html_lines += '<tr> <th> <img src="%s" alt="junk" width="700"> </th></tr>'%img.split("/")[-1]
    html_lines += "</table>\n"

    html_lines += "<h2> Plots for all science targets </h2>\n"
    html_lines += "<table>\n"
    imgs = sorted(list(glob.glob(baseDir + "/plots/quad_science*.png")))
    for img in imgs:
        html_lines += '<tr> <th> <img src="%s" alt="junk" width="700"> </th></tr>'%img.split("/")[-1]
    html_lines += "</table>\n"

    # for m,s,c in zip(meds, stacks, curves):
    #     html_lines += "<tr>\n"
    #     toks = s.split("_")
    #     mjd = int(toks[-2])
    #     sid = int(toks[-1].strip(".png"))
    #     tt = Time(mjd, format="mjd", scale="tai")
    #     html_lines += '<th> <div width="20"> mjd: %i </div> </th>'%mjd
    #     html_lines += '<th> <div width="20"> %s </div> </th>'%tt.to_datetime().date().isoformat()
    #     html_lines += '<th> <img src="%s" alt="junk" width="600"> </th>'%s.split("/")[-1]
    #     html_lines += '<th> <img src="%s" alt="junk" width="500"> </th>'%c.split("/")[-1]
    #     html_lines += '<th> <img src="%s" alt="junk" width="600"> </th>'%m.split("/")[-1]

    #     html_lines += "</tr>\n"


    html_lines += "</body>\n</html>"
    html_file = baseDir + "/plots/warp.html"
    with open(html_file, "w") as f:
        f.write(html_lines)


if __name__ == "__main__":
    makeHtml()
    import pdb; pdb.set_trace()
    # t1 = time.time()
    # df1 = getData("dev")
    # df2 = getData("dev_saved_one")
    # df1.to_parquet("dev.parquet")
    # df2.to_parquet("dev_saved_one.parquet")

    # import pdb; pdb.set_trace()

    df1 = pandas.read_parquet("dev.parquet")
    df2 = pandas.read_parquet("dev_saved_one.parquet")
    # import pdb; pdb.set_trace()

    df1s = df1[df1.objtype=="standard"]
    df2s = df2[df2.objtype=="standard"]

    df1sList = []
    df2sList = []
    for band in ["g","r","i"]:
        df1s["%s_ratio"%band] = df1s["%s_synflux"%band]/df1s["%s_calibflux"%band]
        df1s = df1s[df1s["%s_ratio"%band] > 0]
        df1s["%s_logratio"%band] = numpy.log(df1s["%s_ratio"%band])
        df1sList.append(df1s)

        df2s["%s_ratio"%band] =  df2s["%s_synflux"%band]/df2s["%s_calibflux"%band]
        df2s = df2s[df2s["%s_ratio"%band] > 0]
        df2s["%s_logratio"%band] = numpy.log(df2s["%s_ratio"%band])
        df2sList.append(df2s)

    df1s = pandas.concat(df1sList)
    df2s = pandas.concat(df2sList)

    xlims = numpy.array([-0.8,0.8])
    bins = numpy.linspace(xlims[0], xlims[1], 40)

    fname = "corrected"
    for df in [df1s,df2s]:
        df = df.groupby(["sdss_id", "mjd"]).first()
        fig,axs = plt.subplots(3,1, figsize=(6,10))
        for ii, band in enumerate(["g","r","i"]):
            logratio = df["%s_logratio"%band]
            stdlog = numpy.std(logratio)
            meanlog = numpy.mean(logratio)
            axs[ii].hist(logratio, bins=bins, label="mean=%.2f std=%.2f"%(meanlog,stdlog))
            axs[ii].set_xlim(xlims)
            axs[ii].set_ylim([0,130])
            axs[ii].set_xlabel(band)
            axs[ii].set_ylabel("N standards")
            axs[ii].legend()
        plt.suptitle("%s log (synth/calib) field=%i"%(fname, df.field.iloc[0]))
        plt.savefig(baseDir + "/plots/hist_" + fname + ".png", dpi=250)
        plt.close("all")
        fname = "orig"


    fname = "corrected"
    for df in [df1s,df2s]:
        df = df.groupby(["sdss_id", "mjd"]).first()
        fig,axs = plt.subplots(3,1, figsize=(6,10))
        for ii, band in enumerate(["g","r","i"]):

            sns.boxplot(x="mjd", y="%s_logratio"%band, showfliers=False, ax=axs[ii], data=df)
            axs[ii].set_ylabel("%s band log (synth/calib)"%band)
            axs[ii].set_ylim([-0.2, 0.2])
        plt.suptitle("%s field=%i"%(fname, df.field.iloc[0]))
        axs[ii].set_xlabel("MJD")
        plt.savefig(baseDir + "/plots/mjd_" + fname + ".png", dpi=250)
        plt.close("all")
        fname = "orig"



    for objtype in ["standard", "science"]:
        _df1 = df1[df1.objtype==objtype]
        _df2 = df2[df2.objtype==objtype]
        sdssids = sorted(list(set(_df1.sdss_id)))
        for sdssid in sdssids:
            _d1 = _df1[_df1.sdss_id==sdssid]
            _d2 = _df2[_df2.sdss_id==sdssid]
            gaiaid = _d1.gaia_id.iloc[0]

            desil, desiflux = None, None
            if gaiaid != "-999":

                # none of these have xp spectra
                # query = "SELECT source_id, flux"
                # query += " FROM %s" % db_tab_name
                # query += " WHERE source_id=%s"%gaiaid
                # # print(query)
                # df = pandas.read_sql(query, gaia_connection_string)
                # if len(df) > 0:
                #     print(sdssid, "has gaia xp")

                out = getDesi(int(gaiaid))
                if out is not None:
                    desil, desiflux = out

            mjds = sorted(list(set(_df1.mjd)))
            fig, axs = plt.subplots(2,1, figsize=(8,8))
            for mjd in mjds:
                _dd1 = _d1[_d1.mjd==mjd]
                _dd2 = _d2[_d2.mjd==mjd]

                color = "tab:blue"
                if mjd in [60669,60681]:
                    color = "tab:orange"

                axs[0].plot(_dd2["lambda"].to_numpy(), _dd2["flux"].to_numpy(), '-', color=color, alpha=0.6, lw=1)
                if desil is not None:
                    axs[0].plot(desil, desiflux, ':', color="black", alpha=0.3, lw=1)
                axs[0].set_ylabel("orig flux")
                axs[0].set_xlabel("angstroms")
                percflux = numpy.nanpercentile(_dd2["flux"].to_numpy(), 97)
                if not numpy.isnan(percflux):
                    axs[0].set_ylim([0,percflux*1.5])
                axs[1].plot(_dd1["lambda"].to_numpy(), _dd1["flux"].to_numpy(), '-', color=color, alpha=0.6, lw=1)
                if desil is not None:
                    axs[1].plot(desil, desiflux, ':', color="black", alpha=0.3, lw=1)
                axs[1].set_ylabel("corrected flux")
                axs[1].set_xlabel("angstroms")
                if not numpy.isnan(percflux):
                    axs[1].set_ylim([0,percflux*1.5])

            plt.suptitle("objtype=%s sdssid=%i"%(objtype, sdssid))
            plt.savefig(baseDir + "/plots/quad_%s_%i.png"%(objtype, sdssid), dpi=250)
            plt.close("all")

            # import pdb; pdb.set_trace()




    # import pdb; pdb.set_trace()


    # nXP = 0
    # gaia_ids = list(set(df1[df1.gaia_g < 17.65]["gaia_id"]) - set(["-999"]))
    # for gaia_id in gaia_ids:
    #     print("gaia_id", gaia_id)

    #     query = "SELECT source_id, flux"
    #     query += " FROM %s" % db_tab_name
    #     query += " WHERE source_id=%s"%gaia_id
    #     # print(query)
    #     df = pandas.read_sql(query, gaia_connection_string)
    #     if len(df) > 0:
    #         nXP += 1

    # nDesi = 0

    # ###### ilijas code ##############


    # client = SparclClient()
    # desi = Table.read('/uufs/chpc.utah.edu/common/home/u0449727/work/mwsall-pix-iron.fits', hdu=2)
    # gaia = Table.read('/uufs/chpc.utah.edu/common/home/u0449727/work/mwsall-pix-iron.fits', hdu=5)

    # _gaia_ids = [int(x) for x in gaia_ids]
    # idx_gaia = numpy.isin(gaia['SOURCE_ID'], _gaia_ids)
    # tids = numpy.array(desi['TARGETID'][idx_gaia])
    # foundgaia = gaia['SOURCE_ID'][idx_gaia]

    # print("tids", tids)

    # inc = ['flux', 'ivar', 'wavelength', 'specprimary', 'survey', 'program', 'targetid']
    # res = client.retrieve_by_specid(specid_list = [int(tids[i]) for i in range(len(tids))],
    #                                 include = inc,
    #                                 dataset_list = ['DESI-DR1'])

    # records = res.records

    # ## Select the primary spectrum
    # spec_primary = numpy.array([records[jj].specprimary for jj in range(len(records))])
    # ti = numpy.array([records[jj].targetid for jj in range(len(records))])

    # # grab the spectra
    # lam_primary = []
    # flam_primary = []
    # for i in range(len(tids)):
    #     primary_ii = numpy.where((spec_primary == True) & (tids[i] == ti))[0][0]

    #     lam_primary.append(records[primary_ii].wavelength)
    #     flam_primary.append(records[primary_ii].flux)


    # # import pdb; pdb.set_trace()
    # for ii, gaia_id in enumerate(foundgaia):
    #     fig, axs = plt.subplots(2,1, figsize=(8,8))

    #     _df1 = df1[df1.gaia_id==str(gaia_id)].sort_values("lambda")
    #     _df2 = df2[df2.gaia_id==str(gaia_id)].sort_values("lambda")
    #     if _df1.field.iloc[0] != 101474:
    #         continue

    #     l1 = _df1["lambda"].to_numpy()
    #     f1 = _df1["flux"].to_numpy()
    #     l2 = _df2["lambda"].to_numpy()
    #     f2 = _df2["flux"].to_numpy()
    #     l3 = lam_primary[ii]
    #     f3 = flam_primary[ii]

    #     axs[0].plot(l1, f1, alpha=0.7, lw=1, label="corrected")
    #     axs[0].plot(l2, f2, alpha=0.7, lw=1, label="original")
    #     axs[0].plot(l3, f3, alpha=0.7, lw=1, label="desi")
    #     axs[0].legend()

    #     normRange = [5000,5050]
    #     a1 = numpy.argmin(numpy.abs(l1-normRange[0]))
    #     a2 = numpy.argmin(numpy.abs(l1-normRange[1]))
    #     f1 = f1 / numpy.nanmedian(f1[a1:a2])

    #     a1 = numpy.argmin(numpy.abs(l2-normRange[0]))
    #     a2 = numpy.argmin(numpy.abs(l2-normRange[1]))
    #     f2 = f2 / numpy.nanmedian(f2[a1:a2])

    #     a1 = numpy.argmin(numpy.abs(l3-normRange[0]))
    #     a2 = numpy.argmin(numpy.abs(l3-normRange[1]))
    #     f3 = f3 / numpy.nanmedian(f3[a1:a2])

    #     axs[1].plot(l1, f1, alpha=0.7, lw=1, label="corrected")
    #     axs[1].plot(l2, f2, alpha=0.7, lw=1, label="original")
    #     axs[1].plot(l3, f3, alpha=0.7, lw=1, label="desi")



    #     plt.suptitle("objtype %s"%_df1.objtype.iloc[0])
    #     plt.savefig(baseDir + "/plots/g_%i.png"%ii, dpi=250)
    #     plt.close('all')
    # #############################################


    # sdssIDs = list(set(df1.sdss_id))
    # plt.figure()
    # for sdssID in sdssIDs:
    #     _d1 = df1[df1.sdss_id==sdssID].sort_values("lambda")
    #     _d2 = df2[df2.sdss_id==sdssID].sort_values("lambda")
    #     if numpy.sum(_d1.flux) == 0:
    #         continue
    #     plt.plot(_d1["lambda"], _d1.flux / _d2.flux, '-k', alpha=0.1, lw=2)

    # plt.ylim([-2,2])
    # plt.savefig(baseDir +"/plots/relflux.png", dpi=250)



