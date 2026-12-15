# Third-party notices and license scope

## Original EcoVision software

Original independently authored software is offered under the MIT terms in `LICENSE`, subject to the rights of its contributors. The MIT grant does not override third-party license terms or the PlantVillage scope below. Dependencies retain their respective licenses.

## PlantVillage (A3) — CC BY-SA 3.0 Unported

- David P. Hughes and Marcel Salathé (2015), *An open access repository of images on plant health to enable the development of mobile disease diagnostics*: https://arxiv.org/abs/1511.08060 (page 7, dataset and trained-algorithm license statement).
- Sharada P. Mohanty, David P. Hughes and Marcel Salathé (2016), *Using Deep Learning for Image-Based Plant Disease Detection*, https://doi.org/10.3389/fpls.2016.01419.
- Dataset: https://huggingface.co/datasets/mohanty/PlantVillage ; author repository: https://github.com/spMohanty/PlantVillage-Dataset (pinned revision `7f7ecc7e1eaca78107e3affe7cb5abd9427e139a`).
- License: https://creativecommons.org/licenses/by-sa/3.0/ ; legal code: https://creativecommons.org/licenses/by-sa/3.0/legalcode.
- The original dataset release expressly includes algorithms trained on it in its ShareAlike terms. Accordingly, the EcoVision PlantVillage-derived model (`models/images/`), PlantVillage-specific algorithm implementation (`src/images/`, relevant portions of the backend, frontend, training/qualification scripts and tests), `notebooks/03_plant_disease_classification.ipynb`, PlantVillage-derived figures, metrics, splits and qualification evidence (`results/images/`, relevant portions of `docs/evidence/`) are distributed under CC BY-SA 3.0 to the extent EcoVision can grant those rights. This includes modified/preprocessed and reproduced PlantVillage-derived material in the release. The original dataset attribution and applicable license terms must be preserved.
- Changes: EcoVision selected the color-image subset, performed grouping and partitioning, extracted classical image features, trained and evaluated classifiers, and created derived results and figures. Raw image datasets are not included. No endorsement by the original authors is implied.

## Beijing Multi-Site Air Quality (A1) — CC BY 4.0

- S. Chen (2019), Beijing Multi-Site Air-Quality Data, UCI Machine Learning Repository: https://doi.org/10.24432/C5RK5G ; https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data.
- Zhang et al. (2017), *Causal analysis of air pollution*, https://doi.org/10.1098/rspa.2017.0050.
- License: https://creativecommons.org/licenses/by/4.0/ . EcoVision performed preprocessing, temporal splitting, feature engineering, model training and evaluation. Dataset-derived outputs and model artifacts are offered under CC BY 4.0 to the extent applicable; independent software remains within the scoped MIT grant. Mirror provenance and limitations are recorded in `data/air_quality/manifest.json`; no mirror software or raw archive is redistributed.

## Covertype (A2) — CC BY 4.0

- Jock Blackard (1998), Covertype, UCI Machine Learning Repository: https://doi.org/10.24432/C50K5N ; https://archive.ics.uci.edu/dataset/31/covertype.
- License: https://creativecommons.org/licenses/by/4.0/ . EcoVision performed preprocessing, partitioning, model training and evaluation. Dataset-derived outputs and model artifacts are offered under CC BY 4.0 to the extent applicable; independent software remains within the scoped MIT grant. Raw dataset is not redistributed.

## Release limitations

The original project is an academic demonstration, not a field-validated diagnostic or production deployment. Historical acceptance documents preserve the state at their original checkpoints; they are not current release status statements. Known dependency advisories require evaluation before any internet-facing deployment. Publication assumes all participating rights holders have authorized release of their contributions. The notices do not claim ownership of upstream datasets or third-party software.
