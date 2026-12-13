# Reference-library side of the Circadian Workbench comparison.
#
# Usage: Rscript reference_libraries.R <input_csv> <output_dir>
#
# <input_csv> has columns trace,hours,value,interval_minutes,use where `use` is
#   "chisq" - run zeitgebr's Enright chi-square periodogram on the full trace;
#   "jtk"   - run MetaCycle::meta2d(cycMethod = "JTK") on the (sparse) trace.
# Writes zeitgebr_chisq.csv and metacycle_jtk.csv to <output_dir>, every number
# with sprintf("%.17g") (write.csv loses precision) and "\n" line endings.
#
# R finds zeitgebr and MetaCycle the standard way (R_LIBS_USER / R_LIBS);
# this script only loads the packages. meta2d needs a file name even with inDF;
# "library_jtk.csv" is only a label, nothing is read or written under it.

suppressPackageStartupMessages({
  library(zeitgebr)
  library(MetaCycle)
})
data.table::setDTthreads(1L)

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2) stop("usage: Rscript reference_libraries.R <input_csv> <output_dir>")
input <- read.csv(args[1], colClasses = c("character", "numeric", "numeric", "numeric", "character"))
out_dir <- args[2]
num <- function(x) ifelse(is.na(x), "", sprintf("%.17g", x))
write_lines <- function(frame, path) {
  con <- file(path, open = "wb")
  writeLines(c(paste(names(frame), collapse = ","),
               do.call(paste, c(frame, sep = ","))), con, sep = "\n")
  close(con)
}

# --- Enright chi-square: zeitgebr::chi_sq_periodogram -----------------------
# Period grid 18-30 h every 0.05 h, in seconds as zeitgebr expects (integers, so
# the grid itself is exact). `q_whole_cycles` re-runs zeitgebr's own Qp function
# (calc_Qp) on the first floor(N / P) * P samples only: the whole-cycle data
# Circadian Workbench folds. It isolates the statistic from the data window.
chisq_rows <- list()
chisq <- input[input$use == "chisq", ]
for (name in sort(unique(chisq$trace))) {
  rows <- chisq[chisq$trace == name, ]
  rows <- rows[order(rows$hours), ]
  values <- rows$value
  rate <- 1 / (rows$interval_minutes[1] * 60)
  spectrum <- chi_sq_periodogram(values, period_range = c(64800, 108000),
                                 sampling_rate = rate, alpha = 0.05,
                                 time_resolution = 180)
  fold <- round(spectrum$period * rate)
  # calc_Qp depends on the period only through the fold length, so it is run
  # once per distinct fold length (the slow part of this script otherwise).
  folds <- sort(unique(fold))
  by_fold <- vapply(folds, function(p) {
    used <- floor(length(values) / p) * p
    zeitgebr:::calc_Qp(p / rate, values[seq_len(used)], rate)
  }, numeric(1))
  whole <- by_fold[match(fold, folds)]
  chisq_rows[[name]] <- data.frame(
    trace = name,
    period_seconds = num(spectrum$period),
    fold_bins = num(fold),
    samples = num(length(values)),
    q_full = num(spectrum$power),
    p_full = num(spectrum$p_value),
    q_whole_cycles = num(whole),
    stringsAsFactors = FALSE)
}
write_lines(do.call(rbind, chisq_rows), file.path(out_dir, "zeitgebr_chisq.csv"))

# --- JTK_CYCLE: MetaCycle::meta2d(cycMethod = "JTK") -------------------------
jtk <- input[input$use == "jtk", ]
names <- sort(unique(jtk$trace))
times <- sort(unique(jtk$hours))
wide <- data.frame(CycID = names, stringsAsFactors = FALSE)
for (t in times) {
  wide[[paste0("T", t)]] <- vapply(names, function(n) {
    jtk$value[jtk$trace == n & jtk$hours == t]
  }, numeric(1))
}
result <- meta2d(infile = "library_jtk.csv", filestyle = "csv", timepoints = times,
                 minper = 20, maxper = 28, cycMethod = "JTK",
                 outputFile = FALSE, outIntegration = "onlyIntegration",
                 adjustPhase = "predictedPer", releaseNote = FALSE, inDF = wide)$meta
result <- result[order(result$CycID), ]
write_lines(data.frame(
  trace = result$CycID,
  p_value = num(as.numeric(result$JTK_pvalue)),
  bh_q = num(as.numeric(result$JTK_BH.Q)),
  period_hours = num(as.numeric(result$JTK_period)),
  phase_hours = num(as.numeric(result$JTK_adjphase)),
  amplitude = num(as.numeric(result$JTK_amplitude)),
  stringsAsFactors = FALSE), file.path(out_dir, "metacycle_jtk.csv"))

cat(sprintf("R %s; zeitgebr %s; MetaCycle %s\n", getRversion(),
            packageVersion("zeitgebr"), packageVersion("MetaCycle")))
