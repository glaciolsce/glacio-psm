# GLACIO PSM

GLACIO PSM is the Proxy System Model developed at LSCE (Laboratoire des Sciences du Climat et de l'Environnement) by GLACIO team (https://www.lsce.ipsl.fr/archives-traceurs/glaccios/).
This model is made to build modeled ice cores using isotopic enabled atmospheric model outputs (isotopic composition of precipitation, etc.).
Here after VFC (Virtual Firn Cores) refers to first version of the model only designed for firn.

# References

Matlab source code (using temperature as isotopic signal) first published in:  
- Casado et al., 2020 (https://doi.org/10.5194/cp-16-1581-2020))  
Stratigraphic noise from:  
- Laepple et al., 2018 (https://doi.org/10.5194/tc-12-169-2018)  
SNOWPACK package:  
- Conesa et al., preprint (https://egusphere.copernicus.org/preprints/2025/egusphere-2025-5504/)  
Case study using isotopes composition outputs of isotopic-enabled GCM (Global Climate Model):  
- Leroy-Dos Santos et al., 2023 (https://doi.org/10.5194/tc-17-5241-2023)  
- Tcheng et al., preprint (https://doi.org/10.5194/egusphere-2025-2863)  

# Installation

> [!tip] Use virtual environment
> Before going further, make sure you have an active virtual environment.
> Python environments ensure the dependency conflicts don't occur.
> Use `python -m venv my_venv && source my_venv/bin/activate` or tools like [uv](https://docs.astral.sh/uv/getting-started/)
> to create your environment.

## For pure usage with pip

```sh
pip install git+https://gitlab.in2p3.fr/ipsl/lsce/glaccios/glacio-psm.git
```

## For pure usage with conda

```sh
conda activate "<YOUR_ENVIRONMENT>"
# We use the fact, that currently activated Python comes from the conda
python -m pip install git+https://gitlab.in2p3.fr/ipsl/lsce/glaccios/glacio-psm.git
```

## For development

```sh
git clone git@gitlab.in2p3.fr:ipsl/lsce/glaccios/glacio-psm.git
cd glacio-psm/
pip install -e . 
```

Installation with the `-e` flag will automatically reflect any change you make to the `glacio-psm/` source code.

# Main scripts

MAKE_VFC_single.py:
Script that computes VFC from one model grid points data series

MAKE_VFC_Parralle.py:
Script that uses the _numba_ package _guvectorize_ to parrallelize the VFC computation over selected grid points or a domain.

VFC_TEST.py:
Script that computes VFC at three locationsd defined as case studies:
- Dome C : mean annual accumulation: 23 mm of we
- ASUMA Stop 0 : mean annual accumulation: 152 mm of we
- IC10NAB5 (DML): mean annual accumulation: 291 mm of we


# Inputs

## Model outputs needed
The core function of GLACIO PSM, Profil_gen.py, takes 10 (upto commit 6ad0d928) within 7 model outputs :

see https://zenodo.org/records/17779965 for LMDZ-iso
see https://doi.pangaea.de/10.1594/PANGAEA.741917 for topography (only for maps plots)

All model outputs should be at the same resolution (hourly, daily, monthly, etc.) so with the same length:
1D vectors
time : timestamp in seconds
temp : surface temperature
prec : precipitation amount in mm of we
precipd18O : isotopic composition of precipitation
precipdD : isotopic composition of precipitation
Scalar
sp : mean surface pressure
Polynomial
rho: surface density or polynome coefficient of density profil (density vs depth)

Option 1 : 'pickle' blabla
Option 2 : load your own data or load it from Zenodo :


# Work in progress

## Description
Let people know what your project can do specifically. Provide context and add a link to any reference visitors might be unfamiliar with. A list of Features or a Background subsection can also be added here. If there are alternatives to your project, this is a good place to list differentiating factors.

## Badges
On some READMEs, you may see small images that convey metadata, such as whether or not all the tests are passing for the project. You can use Shields to add some to your README. Many services also have instructions for adding a badge.

## Visuals
Depending on what you are making, it can be a good idea to include screenshots or even a video (you'll frequently see GIFs rather than actual videos). Tools like ttygif can help, but check out Asciinema for a more sophisticated method.

## Installation
Within a particular ecosystem, there may be a common way of installing things, such as using Yarn, NuGet, or Homebrew. However, consider the possibility that whoever is reading your README is a novice and would like more guidance. Listing specific steps helps remove ambiguity and gets people to using your project as quickly as possible. If it only runs in a specific context like a particular programming language version or operating system or has dependencies that have to be installed manually, also add a Requirements subsection.

## Usage
Use examples liberally, and show the expected output if you can. It's helpful to have inline the smallest example of usage that you can demonstrate, while providing links to more sophisticated examples if they are too long to reasonably include in the README.

## Support
Tell people where they can go to for help. It can be any combination of an issue tracker, a chat room, an email address, etc.

## Roadmap
If you have ideas for releases in the future, it is a good idea to list them in the README.

## Contributing
State if you are open to contributions and what your requirements are for accepting them.

For people who want to make changes to your project, it's helpful to have some documentation on how to get started. Perhaps there is a script that they should run or some environment variables that they need to set. Make these steps explicit. These instructions could also be useful to your future self.

You can also document commands to lint the code or run tests. These steps help to ensure high code quality and reduce the likelihood that the changes inadvertently break something. Having instructions for running tests is especially helpful if it requires external setup, such as starting a Selenium server for testing in a browser.

## Authors and acknowledgment
Show your appreciation to those who have contributed to the project.

## License
For open source projects, say how it is licensed.

## Project status
If you have run out of energy or time for your project, put a note at the top of the README saying that development has slowed down or stopped completely. Someone may choose to fork your project or volunteer to step in as a maintainer or owner, allowing your project to keep going. You can also make an explicit request for maintainers.
