"""Run the ATI thalweg workflow with a provided PRA raster instead of the ATI PRA delineation.

Usage (from the AvalancheTerrainIdentification root, dev environment):
    python -X utf8 workflows/runThalwegOwnPra.py <avaDir> <demFile> <forestFile> <praFile> <engine> <cpuCount> <maxChunks>

- avaDir: new or empty project folder; Inputs and Outputs are created in it
- demFile: DEM with a plain EPSG CRS
- forestFile, praFile: binary rasters with the CRS and cell size of the DEM, aligned to its grid
- engine: numba or python
- cpuCount: number of processes for com4FlowPy
- maxChunks: every chunk returns 12 rasters of the tile that are kept in memory until the tile is finished

The com4FlowPy settings in FLOWPY_OVERRIDES are those of the Klondike runs.
"""
import logging
import pathlib
import sys
import time

import numpy as np
import rasterio
from rasterio.windows import from_bounds

FLOWPY_OVERRIDES = {
    "alpha": "20",
    "exp": "8",
    "flux_threshold": "3.0e-4",
    "max_z": "175",
    "variableUmaxLim": "False",
    "variableAlpha": "False",
    "variableExponent": "False",
    "thalwegVariables": "['x', 'y', 's', 'zDelta']",
}

log = logging.getLogger("runThalwegOwnPra")


def readOnDemGrid(path: pathlib.Path, demFile: pathlib.Path) -> np.ndarray:
    """Read a raster on the grid of the DEM; cells outside the raster and its nodata cells are 0."""
    try:
        with rasterio.open(demFile) as dem, rasterio.open(path) as src:
            if src.crs != dem.crs or src.res != dem.res:
                raise ValueError(f"{path} has another CRS or cell size than the DEM")
            window = from_bounds(*dem.bounds, transform=src.transform)
            if abs(window.col_off - round(window.col_off)) > 1e-6 or abs(window.row_off - round(window.row_off)) > 1e-6:
                raise ValueError(f"{path} is shifted against the DEM grid by a fraction of a cell")
            data = src.read(1, window=window, boundless=True, fill_value=0, out_shape=dem.shape)
            if src.nodata is not None:
                data[data == src.nodata] = 0
    except Exception as error:
        raise RuntimeError(f"could not read {path} on the grid of {demFile}: {error}") from error
    return data


def writeLikeDem(data: np.ndarray, demFile: pathlib.Path, target: pathlib.Path, dtype: str, nodata: float) -> None:
    """Write an array with the georeference of the DEM."""
    try:
        with rasterio.open(demFile) as dem:
            profile = dem.profile
        profile.update(dtype=dtype, nodata=nodata, compress="deflate")
        target.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(target, "w", **profile) as dst:
            dst.write(data.astype(dtype), 1)
    except Exception as error:
        raise RuntimeError(f"could not write {target}: {error}") from error


def prepareInputs(avaDir: pathlib.Path, demFile: pathlib.Path, forestFile: pathlib.Path) -> pathlib.Path:
    """Write the DEM and the forest raster (on the DEM grid) to the Inputs of a new avalanche directory."""
    if avaDir.exists() and any(avaDir.iterdir()):
        raise FileExistsError(f"{avaDir} exists and is not empty")
    try:
        with rasterio.open(demFile) as dem:
            demData = dem.read(1)
            demNodata = dem.nodata
    except Exception as error:
        raise RuntimeError(f"could not read the DEM {demFile}: {error}") from error
    demTarget = avaDir / "Inputs" / demFile.name
    writeLikeDem(demData, demFile, demTarget, "float32", demNodata)
    forest = readOnDemGrid(forestFile, demFile)
    writeLikeDem(forest, demFile, avaDir / "Inputs" / "RES" / "forest.tif", "float32", -9999)
    log.info("DEM %s cells, %d valid; forest cells: %d", demData.shape, int((demData != demNodata).sum()),
             int((forest > 0).sum()))
    return demTarget


def main(avaDir: pathlib.Path, demFile: pathlib.Path, forestFile: pathlib.Path, praFile: pathlib.Path,
         engine: str, cpuCount: str, maxChunks: str) -> None:
    """Prepare the avalanche directory and run the thalweg workflow with the provided PRA raster."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    # the ATI packages (modules, workflows) are imported from the current directory
    sys.path.insert(0, str(pathlib.Path.cwd()))
    import avaframe.in3Utils.cfgUtils as cfgUtils
    import modules.mod1Release.praDelineationVeitinger as praDelineationVeitinger
    import workflows.runThalwegAnalysis as runThalwegAnalysis

    demTarget = prepareInputs(avaDir, demFile, forestFile)

    def providePra(cfg, avaDir=None, **kwargs):
        """Write the provided PRA raster where the workflow expects the delineated PRA."""
        pra = readOnDemGrid(praFile, demTarget)
        pra = (pra > 0).astype("int16")
        with rasterio.open(demTarget) as dem:
            demData = dem.read(1)
            demNodata = dem.nodata
        pra[demData == demNodata] = 0
        target = pathlib.Path(avaDir) / "Outputs" / "PraDelineation" / "pra_binary_provided.tif"
        writeLikeDem(pra, demTarget, target, "int16", demNodata)
        log.info("Provided PRA written to %s: %d release cells", target, int(pra.sum()))

    praDelineationVeitinger.runPraDelineation = providePra

    getGeneralConfig = cfgUtils.getGeneralConfig

    def getGeneralConfigWithCpuCount(*args, **kwargs):
        """Return the general AvaFrame configuration with nCPU set to cpuCount."""
        cfgMain = getGeneralConfig(*args, **kwargs)
        if cfgMain.has_section("MAIN") and cfgMain.has_option("MAIN", "nCPU"):
            cfgMain["MAIN"]["nCPU"] = cpuCount
        return cfgMain

    cfgUtils.getGeneralConfig = getGeneralConfigWithCpuCount

    cfg = cfgUtils.getModuleConfig(runThalwegAnalysis)
    flowPyCfg = cfg["com4FlowPy_com4FlowPy_override"]
    flowPyCfg["engine"] = engine
    flowPyCfg["maxChunks"] = maxChunks
    for key, value in FLOWPY_OVERRIDES.items():
        flowPyCfg[key] = value

    start = time.time()
    status = "FAILED"
    try:
        runThalwegAnalysis.thalwegAnalysisMain(avaDir=str(avaDir), cfgThalwegAnalysis=cfg)
        status = "finished"
    finally:
        message = "workflow %s, engine=%s cpuCount=%s maxChunks=%s, wall time %.1f s" % (
            status, engine, cpuCount, maxChunks, time.time() - start)
        (avaDir / "wallTime.txt").write_text(message + "\n", encoding="utf-8")
        log.info(message)


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]),
         pathlib.Path(sys.argv[4]), sys.argv[5], sys.argv[6], sys.argv[7])
