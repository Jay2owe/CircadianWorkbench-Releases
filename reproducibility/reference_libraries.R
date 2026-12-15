# Reference-library side of the Circadian Workbench comparison.
#
# Usage: Rscript reference_libraries.R <comparison> <input_csv> <output_dir>
#
# <comparison> is one of library, circacompare, nonparametric, rain_ejtk, wavelet; each has a run_<comparison>
# function below and pins the package versions it was verified with (the run stops on any other version).
#
# library: <input_csv> has columns trace,hours,value,interval_minutes,use where `use` is
#   "chisq" - run zeitgebr's Enright chi-square periodogram on the full trace;
#   "jtk"   - run MetaCycle::meta2d(cycMethod = "JTK") on the (sparse) trace.
# Writes zeitgebr_chisq.csv and metacycle_jtk.csv to <output_dir>, every number
# with sprintf("%.17g") (write.csv loses precision) and "\n" line endings.
#
# R finds the packages the standard way (R_LIBS_USER / R_LIBS); this script only loads them.
# meta2d needs a file name even with inDF;
# "library_jtk.csv" is only a label, nothing is read or written under it.

PINNED_LIBRARY <- c(zeitgebr = "0.3.8", MetaCycle = "1.2.1")

check_pins <- function(pinned) {
  for (pkg in names(pinned)) {
    if (as.character(packageVersion(pkg)) != pinned[[pkg]]) {
      stop(sprintf("%s %s is installed; this comparison pins %s", pkg, packageVersion(pkg), pinned[[pkg]]))
    }
  }
}

run_library <- function(input_path, out_dir) {
  check_pins(PINNED_LIBRARY)
  suppressPackageStartupMessages({
    library(zeitgebr)
    library(MetaCycle)
  })
  data.table::setDTthreads(1L)
  input <- read.csv(input_path, colClasses = c("character", "numeric", "numeric", "numeric", "character"))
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
}

# --- CircaCompare 0.2.0: circacompare() at seeds 1, 2 and 3, and the exact optimum of its model ---------------------
#
# run_circacompare(input_path, out_dir): <input_path> has columns case,period,group,unit,time,value (one row per
# sample, groups "A" and "B"); writes <out_dir>/circacompare.csv with columns case,source,output,value:
#   source "cc_seed<s>"  circacompare() under set.seed(s), coefficients, SEs and p-values from its nls fit; when it
#                        refuses (a group is arrhythmic), its message and circa_single() on each group alone
#   source "replica_r"   the same model solved exactly: each group is a linear cosinor, so the joint optimum is the
#                        pair of per-group least-squares fits; nls-style covariance (sigma pooled over both groups)
#                        from the analytic Jacobian. Our own short R code, not circacompare's.
# Every seed is set immediately before the call it feeds, so splitting the cases over several R processes does not
# change any value. Numbers are written with sprintf("%.17g"), text quoted, "\n" line endings.
PINNED_CIRCACOMPARE <- c(circacompare = "0.2.0")

run_circacompare <- function(input_path, out_dir) {
  for (pkg in names(PINNED_CIRCACOMPARE)) {
    if (as.character(packageVersion(pkg)) != PINNED_CIRCACOMPARE[[pkg]]) {
      stop(sprintf("%s %s is installed; this comparison pins %s", pkg, packageVersion(pkg), PINNED_CIRCACOMPARE[[pkg]]))
    }
  }
  suppressPackageStartupMessages(library(circacompare))
  input <- read.csv(input_path, colClasses = c("character", "numeric", "character", "character", "numeric", "numeric"))
  rows <- list()
  add <- function(case, source, output, value) {
    text <- if (is.character(value)) {
      paste0("\"", gsub("\"", "\"\"", gsub("[\r\n]+", " ", value)), "\"")
    } else sprintf("%.17g", as.numeric(value))
    rows[[length(rows) + 1]] <<- paste(case, source, output, text, sep = ",")
  }

  replica <- function(df, period, case) {
    w <- 2 * pi / period
    est <- list()
    for (g in c("A", "B")) {
      d <- df[df$group == g, ]
      b <- coef(lm(value ~ cos(w * time) + sin(w * time), data = d))
      est[[g]] <- c(k = unname(b[1]), alpha = unname(sqrt(b[2]^2 + b[3]^2)), phi = unname(atan2(b[3], b[2])))
    }
    phi1 <- est$B["phi"] - est$A["phi"]
    phi1 <- ((phi1 + pi) %% (2 * pi)) - pi
    theta <- c(k = est$A[["k"]], k1 = est$B[["k"]] - est$A[["k"]],
               alpha = est$A[["alpha"]], alpha1 = est$B[["alpha"]] - est$A[["alpha"]],
               phi = est$A[["phi"]], phi1 = unname(phi1))
    x <- as.numeric(df$group == "B")
    ang <- w * df$time - (theta["phi"] + theta["phi1"] * x)
    amp <- theta["alpha"] + theta["alpha1"] * x
    res <- df$value - (theta["k"] + theta["k1"] * x + amp * cos(ang))
    J <- cbind(1, x, cos(ang), x * cos(ang), amp * sin(ang), x * amp * sin(ang))
    dfres <- nrow(df) - 6
    s2 <- sum(res^2) / dfres
    se <- sqrt(diag(s2 * solve(crossprod(J))))
    names(se) <- names(theta)
    for (nm in names(theta)) {
      add(case, "replica_r", paste0("coef_", nm), theta[nm])
      add(case, "replica_r", paste0("se_", nm), se[nm])
      add(case, "replica_r", paste0("pcoef_", nm), 2 * pt(-abs(theta[nm] / se[nm]), dfres))
    }
    add(case, "replica_r", "df_residual", dfres)
    add(case, "replica_r", "sigma", sqrt(s2))
    # Per-group rhythmicity: Wald t on alpha at the exact single-group optimum (df = n_g - 3).
    for (g in c("A", "B")) {
      d <- df[df$group == g, ]
      e <- est[[g]]
      a1 <- w * d$time - e[["phi"]]
      Jg <- cbind(1, cos(a1), e[["alpha"]] * sin(a1))
      rg <- d$value - (e[["k"]] + e[["alpha"]] * cos(a1))
      dg <- nrow(d) - 3
      seg <- sqrt(sum(rg^2) / dg * solve(crossprod(Jg))[2, 2])
      add(case, "replica_r", paste0("rhythm_p_", g), 2 * pt(-abs(e[["alpha"]] / seg), dg))
    }
  }

  summary_names <- c(
    "Presence of rhythmicity (p-value) for A" = "rhythm_p_A", "Presence of rhythmicity (p-value) for B" = "rhythm_p_B",
    "A mesor estimate" = "mesor_A", "B mesor estimate" = "mesor_B",
    "Mesor difference estimate" = "diff_mesor", "P-value for mesor difference" = "p_mesor",
    "A amplitude estimate" = "amplitude_A", "B amplitude estimate" = "amplitude_B",
    "Amplitude difference estimate" = "diff_amplitude", "P-value for amplitude difference" = "p_amplitude",
    "A peak time hours" = "peak_A", "B peak time hours" = "peak_B",
    "Phase difference estimate" = "diff_phase", "P-value for difference in phase" = "p_phase",
    "Shared period estimate" = "period")

  for (case in unique(input$case)) {
    df <- input[input$case == case, c("time", "group", "unit", "value")]
    period <- input$period[input$case == case][1]
    replica(df, period, case)
    for (s in c(1L, 2L, 3L)) {
      src <- paste0("cc_seed", s)
      set.seed(s)
      out <- tryCatch(
        suppressMessages(suppressWarnings(circacompare(
          x = df, col_time = "time", col_group = "group", col_outcome = "value",
          period = period, alpha_threshold = 0.05, timeout_n = 2000, suppress_all = TRUE))),
        error = function(e) e)
      if (inherits(out, "error")) {
        add(case, src, "error", conditionMessage(out))
        # Refused: the per-group fits are still wanted, from circa_single on each group alone.
        for (g in c("A", "B")) {
          set.seed(s)
          one <- tryCatch(suppressMessages(suppressWarnings(circa_single(
            x = df[df$group == g, ], col_time = "time", col_outcome = "value", period = period,
            timeout_n = 2000, return_figure = FALSE, suppress_all = TRUE))), error = function(e) e)
          if (inherits(one, "error")) {
            add(case, src, paste0("error_single_", g), conditionMessage(one))
          } else {
            sm <- one$summary
            add(case, src, paste0("rhythm_p_", g), sm$value[sm$parameter == "rhythmic_p"])
            add(case, src, paste0("mesor_", g), sm$value[sm$parameter == "mesor"])
            add(case, src, paste0("amplitude_", g), sm$value[sm$parameter == "amplitude"])
            add(case, src, paste0("peak_", g), sm$value[sm$parameter == "peak_time_hours"])
          }
        }
        next
      }
      sm <- out$summary
      nm <- summary_names[sm$parameter]
      nm[is.na(nm)] <- paste0("summary:", sm$parameter[is.na(nm)])
      for (j in seq_along(nm)) add(case, src, nm[[j]], sm$value[j])
      co <- summary(out$fit)$coefficients
      for (p in rownames(co)) {
        add(case, src, paste0("coef_", p), co[p, 1])
        add(case, src, paste0("se_", p), co[p, 2])
        add(case, src, paste0("pcoef_", p), co[p, 4])
      }
      add(case, src, "df_residual", df.residual(out$fit))
      add(case, src, "sigma", summary(out$fit)$sigma)
    }
  }
  con <- file(file.path(out_dir, "circacompare.csv"), open = "wb")
  writeLines(c("case,source,output,value", unlist(rows)), con, sep = "\n")
  close(con)
  cat(sprintf("R %s; circacompare %s\n", getRversion(), packageVersion("circacompare")))
}

# --- nparACT 0.9.1: nparACT_base, IS, IV, RA, L5, M10 and the L5/M10 start times ----------------------------------
#
# run_nonparametric(input_path, out_dir): <input_path> has columns record_id,epoch_seconds,time,activity (one row per
# sample, time "YYYY-MM-DD HH:MM:SS", "NA" = missing value); writes <out_dir>/nparact.csv with one row per record and
# setting (fulldays = nparACT's default fulldays = TRUE; all_days = fulldays = FALSE; cutoff = 1, its default, in
# both; plot = FALSE). Columns: record_id, setting, refused (1 when nparACT_base stopped with an error), message
# (that error or any warning, quoted), then IS, IV, RA, L5, M10 as numbers (sprintf("%.17g") of the value nparACT
# returns; it rounds them to two decimals itself) and L5_starttime, M10_starttime as nparACT prints them ("HH:MM:SS";
# "NA" is what it prints for a start at midnight). nparACT is GPL-3 and is called as a black box: only the exported
# nparACT_base is run and only its returned list is read. It draws no random numbers.
PINNED_NONPARAMETRIC <- c(nparACT = "0.9.1")

run_nonparametric <- function(input_path, out_dir) {
  for (pkg in names(PINNED_NONPARAMETRIC)) {
    if (as.character(packageVersion(pkg)) != PINNED_NONPARAMETRIC[[pkg]]) {
      stop(sprintf("%s %s is installed; this comparison pins %s", pkg, packageVersion(pkg), PINNED_NONPARAMETRIC[[pkg]]))
    }
  }
  suppressPackageStartupMessages(library(nparACT))
  input <- read.csv(input_path, colClasses = c("character", "numeric", "character", "numeric"), na.strings = "NA")
  settings <- list(fulldays = TRUE, all_days = FALSE)
  quote <- function(text) paste0("\"", gsub("\"", "\"\"", gsub("[\r\n]+", " ", text)), "\"")
  number <- function(v) if (is.null(v) || length(v) == 0 || is.na(v)) "" else sprintf("%.17g", as.numeric(v))
  clock <- function(v) if (is.null(v) || length(v) == 0 || is.na(v)) "NA" else as.character(v)
  lines <- "record_id,setting,refused,message,IS,IV,RA,L5,M10,L5_starttime,M10_starttime"
  for (id in sort(unique(input$record_id))) {
    rec <- input[input$record_id == id, ]
    rate <- 1 / rec$epoch_seconds[1]
    for (setting in names(settings)) {
      # nparACT_base takes the name of a data frame (time, activity) in the global environment.
      assign("nonparametric_record", rec[, c("time", "activity")], envir = globalenv())
      message <- ""
      res <- tryCatch(
        withCallingHandlers(
          nparACT_base("nonparametric_record", SR = rate, cutoff = 1, plot = FALSE, fulldays = settings[[setting]]),
          warning = function(w) {
            message <<- paste0(message, "warning: ", conditionMessage(w), "; ")
            invokeRestart("muffleWarning")
          }),
        error = function(e) {
          message <<- paste0(message, "error: ", conditionMessage(e))
          NULL
        })
      refused <- is.null(res)
      lines <- c(lines, paste(
        id, setting, as.integer(refused), quote(message),
        if (refused) "" else number(res$IS), if (refused) "" else number(res$IV),
        if (refused) "" else number(res$RA), if (refused) "" else number(res$L5),
        if (refused) "" else number(res$M10),
        if (refused) "" else clock(res$L5_starttime), if (refused) "" else clock(res$M10_starttime),
        sep = ","))
    }
  }
  rm("nonparametric_record", envir = globalenv())
  con <- file(file.path(out_dir, "nparact.csv"), open = "wb")
  writeLines(lines, con, sep = "\n")
  close(con)
  cat(sprintf("R %s; nparACT %s\n", getRversion(), packageVersion("nparACT")))
}

# --- rain 1.48.0 (Bioconductor, GPL-2): rain() as a black box -------------------------------------------------------
#
# run_rain_ejtk(input_path, out_dir): <input_path> has columns
#   plan,set,design,series_id,sample,value,deltat,period,period_delta,peak_lo,peak_hi,method,replicates,na_rm
# (one row per sample; a missing sample is NA). Each (plan, set, design) block is one rain() call on the matrix of its
# series (one column per series, samples in `sample` order, replicates of a time point adjacent), with the block's
# settings. Writes <out_dir>/rain.csv with columns plan,set,design,series_id,pVal,phase,peak_shape,period, numbers with
# sprintf("%.17g"), "\n" line endings; prints the seconds spent in rain() and then R's version line. rain() draws no
# random numbers (its null distribution is exact), so no seed is needed and splitting the series over several R
# processes does not change any value. Only the exported rain() is called; its source is never read.
PINNED_RAIN_EJTK <- c(rain = "1.48.0")

run_rain_ejtk <- function(input_path, out_dir) {
  for (pkg in names(PINNED_RAIN_EJTK)) {
    if (as.character(packageVersion(pkg)) != PINNED_RAIN_EJTK[[pkg]]) {
      stop(sprintf("%s %s is installed; this comparison pins %s", pkg, packageVersion(pkg), PINNED_RAIN_EJTK[[pkg]]))
    }
  }
  suppressPackageStartupMessages(library(rain))
  input <- read.csv(input_path, colClasses = c("character", "character", "character", "character", "integer",
                                               "numeric", "numeric", "numeric", "numeric", "numeric", "numeric",
                                               "character", "integer", "character"))
  num <- function(x) ifelse(is.na(x), "NA", sprintf("%.17g", x))
  block <- paste(input$plan, input$set, input$design, sep = "|")
  lines <- character(0)
  clock <- proc.time()
  for (key in unique(block)) {
    b <- input[block == key, ]
    ids <- unique(b$series_id)
    x <- sapply(ids, function(id) { r <- b[b$series_id == id, ]; r$value[order(r$sample)] })
    if (is.null(dim(x))) x <- matrix(x, ncol = length(ids))
    colnames(x) <- ids
    s <- b[1, ]
    res <- rain(x, deltat = s$deltat, period = s$period, period.delta = s$period_delta,
                peak.border = c(s$peak_lo, s$peak_hi), nr.series = s$replicates, method = s$method,
                na.rm = as.logical(s$na_rm), adjp.method = "ABH", verbose = FALSE)
    lines <- c(lines, paste(s$plan, s$set, s$design, rownames(res), num(res$pVal), num(res$phase),
                            num(res$peak.shape), num(res$period), sep = ","))
  }
  con <- file(file.path(out_dir, "rain.csv"), open = "wb")
  writeLines(c("plan,set,design,series_id,pVal,phase,peak_shape,period", lines), con, sep = "\n")
  close(con)
  used <- proc.time() - clock
  cat(sprintf("rain_ejtk: %.3f s in rain(), %.3f s CPU\n", used[["elapsed"]], used[["user.self"]] + used[["sys.self"]]))
  cat(sprintf("R %s; rain %s\n", getRversion(), packageVersion("rain")))
}

# --- WaveletComp 1.2: analyze.wavelet on synthetic records ----------------------------------------------------------
#
# run_wavelet(input_path, out_dir): <input_path> has columns plan,interval_hours,dj,lower_hours,upper_hours,value (one
# row per sample in time order; NA = missing sample; NA bounds = WaveletComp's defaults). For every plan, in input
# order, analyze.wavelet runs with make.pval = FALSE (no simulated p-values), loess.span = 0 and verbose = FALSE.
# Writes to <out_dir>:
#   wavelet_meta.csv           plan,status,rows,columns,message: "ok", or "refused" with WaveletComp's message
#                              (it refuses records with missing samples)
#   <plan>__<field>.bin        Power, Ampl, Phase (rows x columns), Power.avg, Period, coi.1, coi.2 as little-endian
#                              float64 in R's column-major order (periods vary fastest), and Ridge as one byte per cell.
#                              These are full matrices (several hundred MB as text), so they are written bit-exact in
#                              binary to the temporary folder and never stored.
# Every seed is set immediately before the call it feeds, so splitting the plans over several R processes changes
# nothing. WaveletComp is GPL-2: only its exported function is called; its source is not read here.
PINNED_WAVELET <- c(WaveletComp = "1.2")

run_wavelet <- function(input_path, out_dir) {
  for (pkg in names(PINNED_WAVELET)) {
    if (as.character(packageVersion(pkg)) != PINNED_WAVELET[[pkg]]) {
      stop(sprintf("%s %s is installed; this comparison pins %s", pkg, packageVersion(pkg), PINNED_WAVELET[[pkg]]))
    }
  }
  suppressPackageStartupMessages(library(WaveletComp))
  input <- read.csv(input_path, colClasses = c("character", rep("numeric", 5)))
  put <- function(plan, field, x, size = 8) {
    con <- file(file.path(out_dir, paste0(plan, "__", field, ".bin")), "wb")
    if (size == 1) writeBin(as.integer(x), con, size = 1) else writeBin(as.double(x), con, size = 8, endian = "little")
    close(con)
  }
  meta <- character(0)
  for (plan in unique(input$plan)) {
    rows <- input[input$plan == plan, ]
    call.args <- list(my.data = data.frame(x = rows$value), my.series = 1, loess.span = 0,
                      dt = rows$interval_hours[1], dj = rows$dj[1], make.pval = FALSE, verbose = FALSE)
    if (!is.na(rows$lower_hours[1])) call.args$lowerPeriod <- rows$lower_hours[1]
    if (!is.na(rows$upper_hours[1])) call.args$upperPeriod <- rows$upper_hours[1]
    set.seed(0)  # no random draws without p-values; set anyway so the call is reproducible whatever it does
    w <- tryCatch(do.call(analyze.wavelet, call.args), error = function(e) e)
    if (inherits(w, "error")) {
      message <- gsub("[\r\n,\"]+", " ", conditionMessage(w))
      meta <- c(meta, sprintf("%s,refused,,,\"%s\"", plan, trimws(message)))
      next
    }
    for (field in c("Power", "Ampl", "Phase", "Power.avg", "Period", "coi.1", "coi.2")) put(plan, field, w[[field]])
    put(plan, "Ridge", w$Ridge, size = 1)
    meta <- c(meta, sprintf("%s,ok,%d,%d,", plan, as.integer(w$nr), as.integer(w$nc)))
  }
  con <- file(file.path(out_dir, "wavelet_meta.csv"), open = "wb")
  writeLines(c("plan,status,rows,columns,message", meta), con, sep = "\n")
  close(con)
  cat(sprintf("R %s; WaveletComp %s\n", getRversion(), packageVersion("WaveletComp")))
}

# --- dispatch: run one comparison by name ------------------------------------------------------------------------------
args <- commandArgs(trailingOnly = TRUE)
runners <- list(library = run_library, circacompare = run_circacompare, nonparametric = run_nonparametric,
                rain_ejtk = run_rain_ejtk, wavelet = run_wavelet)
if (length(args) != 3 || !(args[1] %in% names(runners))) {
  stop("usage: Rscript reference_libraries.R <library|circacompare|nonparametric|rain_ejtk|wavelet> <input_csv> <output_dir>")
}
invisible(runners[[args[1]]](args[2], args[3]))
