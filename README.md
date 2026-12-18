# CHX_GISAXS_XPCS_analysis
Full analysis of real-time Coherent-GISAXS/XPCS data from 11-ID CHX beamline at NSLS-II

- **Main compiling and analysis pipeline requires [pyCHX](https://github.com/NSLS2/pyCHX) and is designed to run directly on the [NSLS-II Jupyter Hub](https://jupyter.nsls2.bnl.gov/hub/spawn).**
- **Compatible with the environment and the requirement of the [NSLS-II Jupyter Hub](https://jupyter.nsls2.bnl.gov/hub/spawn) as of Oct. 2026**
- Designed for the real-time Coherent-GISAXS and XPCS data acquired from the Eiger4M in-vacuum on the SAXS table of [NSLS-II 11-ID (CHX) Beamline](https://www.bnl.gov/nsls2/beamlines/beamline.php?r=11-ID)

## Functions for the realtime Coherent-GISAXS/XPCS analysis of CHX data, including:
* Static analysis:
    * Intensity vs q<sub>//</sub> (I vs q<sub>//</sub>) at different times (t)
    * I vs t for different q<sub>//</sub> and fit with an exponential function
    * <u>Growth Rate (R) extraction:</u> R vs q<sub>//</sub> from the fitting parameters of I vs t
* Dynamic analysis:
  * Speckle waterfall plot to determin the speckle motion
  * Two-time Correlation Function (TTCF) with different normalization methods

## To use:
1. `./CHX_pipelines/` includes a Jupyter Notebook as the main data compiling and analysis pipeline (only can be run on the [NSLS-II Jupyter Hub](https://jupyter.nsls2.bnl.gov/hub/spawn))
2. `./CHX_Results/` includes the analysis results from the main data compiling and analysis pipeline as an example
3. `./CHX_func/GISAXS_func/` includes all the Python functions developed for the main analysis pipeline
