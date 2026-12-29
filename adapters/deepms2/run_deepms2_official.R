args = commandArgs(trailingOnly = TRUE)
if (length(args) != 3) {
  stop("usage: run_deepms2_official.R REPOSITORY WORK_DIR STAGE")
}

package.cache = Sys.getenv(
  "DEEPM2_R_PACKAGE_CACHE",
  unset = Sys.getenv("CONDA_PKGS_DIRS", unset = file.path(Sys.getenv("CONDA_ROOT", unset = file.path(Sys.getenv("HOME"), "miniconda3")), "pkgs"))
)
.libPaths(c(Sys.glob(file.path(package.cache, "r-*r45*", "lib", "R", "library")), .libPaths()))

repository = normalizePath(args[[1]], mustWork = TRUE)
work.dir = normalizePath(args[[2]], mustWork = TRUE)
stage = args[[3]]

source(file.path(repository, "code", "init.R"))

if (stage == "generate") {
  setwd(work.dir)
  source(file.path(repository, "code", "scripts", "generate_phosphopeptides.R"))
} else if (stage == "ions_to_msp") {
  setwd(file.path(work.dir, "msp"))
  source(file.path(repository, "code", "scripts", "ions_to_msp_lossST_budding.R"))
} else if (stage == "spectral_matching") {
  setwd(work.dir)
  source(file.path(repository, "code", "scripts", "spectral_matching.R"))
} else if (stage == "write_result") {
  setwd(work.dir)
  file = list.files(pattern = "\\.result\\.csv$")[[1]]
  source(file.path(repository, "code", "scripts", "write_result.R"))
} else {
  stop(paste0("unknown stage: ", stage))
}
