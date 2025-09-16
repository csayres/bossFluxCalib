from astropy.io import fits
from astropy.table import Table
import numpy
from multiprocessing import Pool
import pandas
import os
import subprocess

os.nice(10)

site = "APO"
nProcs = 28


def getBatchList(minMJD, maxMJD):
    ff = fits.open("/uufs/chpc.utah.edu/common/home/sdss50/sdsswork/bhm/boss/spectro/redux/v6_2_0/summary/daily/fieldlist-v6_2_0.fits")
    tt = Table(ff[1].data).to_pandas()
    tt = tt[~tt.DESIGN_MODE.isin(["","bright_time_eng"])]
    tt = tt[tt.OBSERVATORY == site]
    tt = tt[tt.MJD >= minMJD]
    tt = tt[tt.MJD <= maxMJD]
    batchList = []
    for n,g in tt.groupby("FIELD"):
        mjds = sorted(list(set(g.MJD)))
        mjdstr = " ".join(["%i"%x for x in mjds])
        batchList.append([n, mjdstr])

    return batchList

# allFields = list(set(tt.FIELD))
# batchList = []
# for field in allFields:
#     _df = tt[tt.FIELD]

# ff = fits.open("fieldlist-v6_2_0.fits")
# tt = Table(ff[1].data).to_pandas()

# _df = tt[tt.MJD > 60634]
# _df = _df[_df.DESIGN_MODE.isin(designModes)]
# _df = _df[_df.OBSERVATORY==site]
# fields = list(set(_df.FIELD))
# dd = {}
# for n, g in _df.groupby("FIELD"):
#     dd[n] = g.MJD.to_list()

# numpy.random.shuffle(fields)
# nkeep = 50
# fields = fields[:nkeep]

# # write the setup script
# lines = ["module load bhm/conor"]
# for field in fields:
#     mjds = dd[field]
#     mjdstr = " ".join(["%i"%x for x in mjds])
#     lines.append("spplan --sdssv --no_dither --quick --apo --mjd %s --field %s"%(mjdstr,field))
#     lines.append("uubatchpbs --sdssv --obs apo --merge3d --nohp --field %s --nosubmit"%field)

# with open("setup_random.sh", "w") as f:
#     for line in lines:
#         f.write(line+"\n")


def oneField(batch):
    field, mjdstr = batch
    print("running field", field)
    cmd1 = "nice -n 10 spplan --sdssv --no_dither --quick --apo --mjd %s --field %s"%(mjdstr,field)
    p = subprocess.Popen(cmd1, shell=True)
    p.wait()
    cmd2 = "nice -n 10 uubatchpbs --sdssv --obs apo --merge3d --nohp --field %s --nosubmit"%field
    p = subprocess.Popen(cmd2, shell=True)
    p.wait()

    # ff = fits.open("/uufs/chpc.utah.edu/common/home/sdss50/sdsswork/bhm/boss/spectro/redux/v6_2_0/summary/daily/fieldlist-v6_2_0.fits")
    # tt = Table(ff[1].data).to_pandas()
    # tt = tt[~tt.DESIGN_MODE.isin(["","bright_time_eng"])]
    # tt = tt[tt.OBSERVATORY == site]
    # tt = tt[tt.MJD == mjd]
    # if len(tt) == 0:
    #     return
    # import pdb; pdb.set_trace()


if __name__ == "__main__":
    batchList = getBatchList(60634,60758)

    p = Pool(nProcs)
    p.map(oneField, batchList)



    # for batch in batchList:
    #     oneField(batch)
    #     import pdb; pdb.set_trace()

