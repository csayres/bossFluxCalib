from astropy.io import fits
import glob
from pydl.pydlutils.trace import TraceSet, traceset2xy, xy2traceset
import pandas
import numpy

savedDirectory = "dev_saved_one"


def doOneField(fieldID):
    # first find original (non-flux corrected)
    fieldX = str(fieldID)[:-3]
    fieldX = fieldX + "XXX"
    # print("fieldX", fieldX)
    imgs = glob.glob("/uufs/chpc.utah.edu/common/home/sdss50/sdsswork/bhm/boss/spectro/redux/test/conor/%s/fields/%s/%i/spFrame*.fits.gz"%(savedDirectory, fieldX, fieldID))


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

        df = pandas.read_parquet("/uufs/chpc.utah.edu/common/home/u0449727/work/flux/%i/flux_apo_BOSS_%i.parquet"%(mjd,exp))
        for fid, g in df.groupby("fiberId"):
            g = g.sort_values("lambda_grid")
            _flux = flux[fid-1]
            _invvar = ivar[fid-1]
            _lam = lam[fid-1]

            y  = g.fluxOff.to_numpy()/g.fluxOn.to_numpy() #+ 1e-12 # small number to avoid divide by 0
            if numpy.max(y) < 0.01:
                # less than 1% flux ditch this one?
                print("bad fiber!!!")
                ff["PLUGMAP"].data["BADSTDMASK"][fid-1] = 1
                ff["FLUX"].data[fid-1] = numpy.array(_flux * 0, dtype=">f4")
                ff["INVVAR"].data[fid-1] = numpy.array(_flux * 0, dtype=">f4")
                continue
            # interpolate onto data
            print("good fiber!!!!")
            yhat = numpy.interp(_lam, g.lambda_grid.to_numpy(), y)

            dr = numpy.mean((g.xWokObjPredict-g.xWokMeas_x)**2+(g.yWokObjPredict-g.yWokMeas_x)**2)

            _fluxHat = numpy.array(_flux / yhat, dtype=">f4")
            _invvarHat = numpy.array(_invvar * yhat**2, dtype=">f4")

            ff["FLUX"].data[fid-1] = _fluxHat
            ff["INVVAR"].data[fid-1] = _invvarHat
            # import pdb; pdb.set_trace()



            # print(numpy.min(g.lambda_grid), numpy.min(_lam))
            # print(numpy.max(g.lambda_grid), numpy.max(_lam))

        imgOut = img.replace(savedDirectory, "dev")
        ff.writeto(imgOut, overwrite=True, output_verify="ignore")

    reduxs = glob.glob("/uufs/chpc.utah.edu/common/home/sdss50/sdsswork/bhm/boss/spectro/redux/test/conor/%s/fields/%s/%i/redux*"%(savedDirectory, fieldX, fieldID))
    for redux in reduxs:
        with open(redux, "r") as f:
            lines = f.readlines()

        outfile = redux.replace(savedDirectory, "dev")
        with open(outfile, "w") as f:
            for line in lines:
                if "readfibermaps" in line:
                    continue
                if "spreduce2d" in line:
                    continue
                f.write(line)
    # import pdb; pdb.set_trace()




if __name__ == "__main__":
    # 112360 is the RM field
    doOneField(112360)
