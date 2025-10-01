from astropy.io import fits
import glob
from pydl.pydlutils.trace import TraceSet, traceset2xy, xy2traceset
import pandas
import numpy

saveDir = "/uufs/chpc.utah.edu/common/home/sdss50/sdsswork/bhm/boss/spectro/redux/test/conor/dev_orig/"
toDir = "/uufs/chpc.utah.edu/common/home/sdss50/sdsswork/bhm/boss/spectro/redux/test/conor/dev/"
# savedDirectory = "dev_orig"


def doOneField(fieldID, clobber=True):
    # first find original (non-flux corrected)
    fieldX = str(fieldID)[:-3]
    fieldX = fieldX + "XXX"
    saveFieldDir = saveDir + "fields/%s/%i/"%(fieldX, fieldID)
    toFieldDir = toDir + "fields/%s/%i/"%(fieldX, fieldID)
    imgs = glob.glob(saveFieldDir + "spFrame*.fits.gz")


    # print("imgs", imgs)
    for img in imgs:
        ff = fits.open(img)
        flux = ff["FLUX"].data
        ivar = ff["INVVAR"].data # 1/sigma^2
        _, loglam = traceset2xy(TraceSet(ff["WSET"].data))
        lam = 10**loglam
        mjd = ff[0].header["MJD"]
        cam = ff[0].header["CAMERAS"]
        exp = ff[0].header["EXPOSURE"]
        imgStr = img.split("/")[-1]

        try:
            df = pandas.read_parquet("/uufs/chpc.utah.edu/common/home/u0449727/work/flux/%i/flux_apo_BOSS_%i.parquet"%(mjd,exp))
        except:
            print("missing warp file, skipping this exp")
            with open(toFieldDir + "warp_failed_%i_%i_%s_nowarpfile.cslog"%(mjd, fieldID, imgStr), "w") as f:
                pass
            continue

        for fid, g in df.groupby("fiberId"):
            g = g.sort_values("lambda_grid")
            _flux = flux[fid-1]
            _invvar = ivar[fid-1]
            _lam = lam[fid-1]

            y  = g.fluxOff.to_numpy()/g.fluxOn.to_numpy() #+ 1e-12 # small number to avoid divide by 0
            if numpy.max(y) < 0.01:
                # less than 1% flux ditch this one?
                # print("bad fiber!!!")
                ff["PLUGMAP"].data["BADSTDMASK"][fid-1] = 1
                ff["FLUX"].data[fid-1] = numpy.array(_flux * 0, dtype=">f4")
                ff["INVVAR"].data[fid-1] = numpy.array(_flux * 0, dtype=">f4")
                continue
            # interpolate onto data
            # print("good fiber!!!!")
            yhat = numpy.interp(_lam, g.lambda_grid.to_numpy(), y)

            dr = numpy.mean((g.xWokObjPredict-g.xWokMeas_x)**2+(g.yWokObjPredict-g.yWokMeas_x)**2)

            _fluxHat = numpy.array(_flux / yhat, dtype=">f4")
            _invvarHat = numpy.array(_invvar * yhat**2, dtype=">f4")

            ff["FLUX"].data[fid-1] = _fluxHat
            ff["INVVAR"].data[fid-1] = _invvarHat
            # import pdb; pdb.set_trace()



            # print(numpy.min(g.lambda_grid), numpy.min(_lam))
            # print(numpy.max(g.lambda_grid), numpy.max(_lam))

        # imgOut = img.replace(savedDirectory, "dev")
        ff.writeto(toFieldDir + imgStr, overwrite=True, output_verify="ignore")
        with open(toFieldDir + "warp_finished_%i_%i_%s.cslog"%(mjd, fieldID, imgStr), "w") as f:
            pass

    reduxs = glob.glob(saveFieldDir + "redux*")
    for redux in reduxs:
        with open(redux, "r") as f:
            lines = f.readlines()

        # outfile = redux.replace(savedDirectory, "dev")
        with open(toFieldDir + redux.split("/")[-1]):
            for line in lines:
                if "readfibermaps" in line:
                    continue
                if "spreduce2d" in line:
                    continue
                f.write(line)




if __name__ == "__main__":
    updirs = sorted(glob.glob("/uufs/chpc.utah.edu/common/home/sdss50/sdsswork/bhm/boss/spectro/redux/test/conor/dev/fields/*"))
    for updir in updirs:
        fdirs = sorted(glob.glob(updir+"/*"))
        for fdir in fdirs:
            field = int(fdir.split("/")[-1])
            print("processing field", field)
            doOneField(field)
            # import pdb; pdb.set_trace()

    # 112360 is the RM field
    # doOneField(112360)
