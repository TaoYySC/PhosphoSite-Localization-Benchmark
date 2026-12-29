# Derived from DeepMS2-phospho code/scripts/generate_phosphopeptides.R
# Copyright (c) 2020 LMSAC
# Licensed under the GNU General Public License version 2. See COPYING.

library(readr)
psm.file = list.files(pattern = '\\.psm\\.csv$')[1]
psm = read_csv(psm.file)
sequences = unique(gsub('[^A-Z]', '', psm$peptide))

sites = c('S', 'T', 'Y')

lapply(sites, function(site) {
  peptides = do.call(rbind, lapply(sequences, function(sequence) {
    modifications = get.candidate.sites(sequence, 'Phospho', site, max.count = 1)
    if (length(modifications) == 0) {
      data.frame(
        sequence = character(),
        modification = character(),
        stringsAsFactors = FALSE
      )
    }
    else {
      data.frame(
        sequence = sequence,
        modification = unlist(modifications),
        stringsAsFactors = FALSE
      )
    }
  }))
  
  # seq_len(0) is empty; 1:nrow(peptides) becomes c(1,0) when nrow==0 and
  # crashes cohorts that lack the current residue (e.g. no Y in PXD004573).
  if (is.null(peptides) || nrow(peptides) == 0) {
    peptides = data.frame(
      sequence = character(),
      modification = character(),
      stringsAsFactors = FALSE
    )
  } else {
    peptides = do.call(rbind, c(list(peptides), lapply(seq_len(nrow(peptides)), function(i) {
      modifications = get.candidate.sites(peptides$sequence[i], 'Oxidation', 'M', max.count = 5)
      if (length(modifications) == 0) {
        data.frame(
          sequence = character(),
          modification = character(),
          stringsAsFactors = FALSE
        )
      }
      else {
        data.frame(
          sequence = peptides$sequence[i],
          modification = paste0(peptides$modification[i], ';', unlist(modifications)),
          stringsAsFactors = FALSE
        )
      }
    })))
  }

  write.csv(
    peptides, 
    paste0(sub('\\.psm\\.csv$', '', psm.file), '_', site, 'phospho1.peptide.csv'), 
    row.names = FALSE
  )
})
