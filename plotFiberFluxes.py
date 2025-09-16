import pandas
import glob
import os
import matplotlib.pyplot as plt
import numpy
import sys

if __name__ == "__main__":
    mjds = sorted(list(glob.glob("/uufs/chpc.utah.edu/common/home/u0449727/work/flux/*")))
    if len(sys.argv) == 2:
        mjdKeep = [int(sys.argv[1])]
        for _mjd in mjds:
            if "/work/flux/%i"%mjdKeep in _mjd:
                mjds = [_mjd]

    for mjd in mjds:
        if not os.path.exists(mjd+"/plot"):
            os.mkdir(mjd+"/plot")

        dfList = []
        for pf in glob.glob(mjd+"/*.parquet"):
            if "dense" in pf:
                continue
            dfList.append(pandas.read_parquet(pf))
        df = pandas.concat(dfList)
        df = df.sort_values("configID")

        ### build an html table
        html_lines = "<!DOCTYPE html>\n<html>\n<body>\n<table>"

        df["dx"] = df.xWokObjPredict - df.xWokMeas_x
        df["dy"] = df.yWokObjPredict - df.yWokMeas_x
        df["dr"] = numpy.sqrt(df.dx**2+df.dy**2)
        df = df[df.dr < 0.5]

        for _n, _g in df.groupby("configID"):
            for name, group in _g.groupby(["spectrograph", "spectroExpNum"]):

                if name[0] == "AP":
                    # find closest wl to H band center
                    wl = numpy.argmin(numpy.abs(group.lambda_grid-16500))
                    wl = group.lambda_grid.iloc[wl]
                    bands = ["H"]
                    wls = [wl]
                    colors = ["black"]
                else:
                    bands = ["g", "r", "i"]
                    centers = [4686,6165,7481]
                    colors = ["blue", "orange", "red"]
                    wls = []
                    for center in centers:
                        _wl = numpy.argmin(numpy.abs(group.lambda_grid-center))
                        wls.append(group.lambda_grid.iloc[_wl])

                plt.figure(figsize=(6,6))
                for band, wl, color in zip(bands,wls,colors):
                    _group = group[group.lambda_grid==wl]
                    q = plt.quiver(_group.xWokMeas_x, _group.yWokMeas_x, _group.dx, _group.dy,
                        angles="xy", units="xy", lw=1, scale=0.001, color=color, label=band)

                ax = plt.gca()
                ax.quiverkey(q, X=0.3, Y=1.1, U=0.03,
                 label='Quiver key, length = 0.03 mm', labelpos='E')
                plt.axis("equal")
                plt.legend()
                plt.xlabel("xWok (mm)")
                plt.ylabel("yWok (mm)")
                plt.savefig(mjd+"/plot/quiv_%s_%i.png"%(name[0], name[1]))

                plt.figure(figsize=(6,6))
                for band, wl, color in zip(bands,wls,colors):
                    _group = group[group.lambda_grid==wl]
                    plt.hist(_group.dr, bins=30, label=band, color=color, histtype="step")
                plt.legend()
                plt.xlabel("fiber position error (mm)")
                plt.xlim([0, 0.2])
                plt.savefig(mjd+"/plot/hist_%s_%i.png"%(name[0], name[1]))

                plt.figure(figsize=(6,6))
                for n2, g2 in group.groupby("positionerID"):
                    g2 = g2.sort_values("lambda_grid")
                    if name[0] == "AP":
                        leff = g2.lambda_grid / 10000
                    else:
                        leff = g2.lambda_grid
                    plt.plot(leff, g2.fluxOff/g2.fluxOn, '-k', alpha=0.5)
                    if name[0] == "AP":
                        plt.xlabel("microns")
                    else:
                        plt.xlabel("angstroms")
                    plt.ylabel("flux ratio")
                    plt.ylim([-0.2, 1.2])
                plt.savefig(mjd+"/plot/sed_%s_%i.png"%(name[0],name[1]))
                plt.close('all')

                ### plot gfa / time variation through exposure
                df = pandas.read_parquet()
                plt.close('all')

                html_lines += "<tr>\n"
                html_lines += "<th>\n"
                html_lines += "<table>\n"
                html_lines += "<tr>\n"
                html_lines += '<tr> <th> %s exposure=%i </th> </tr>\n'%(name[0], name[1])
                html_lines += "<tr> <th> configID=%i</th> </tr>\n"%(_n)
                html_lines += "<tr> <th> designID=%i</th></tr>\n"%(group.design_id.iloc[0])
                html_lines += "</table>\n"
                html_lines += "</th>\n"

                pnames = ["quiv", "hist", "sed"]
                for pname in pnames:
                    img = "%s_%s_%i.png"%(pname, name[0],name[1])
                    html_lines += '<th> <img src="%s" alt="junk"> </th>\n'%img
                html_lines += "</tr>\n"
        html_lines += "</table>\n</body>\n</html>"
        html_file = mjd + "/plot/viz.html"
        with open(html_file, "w") as f:
            f.write(html_lines)
