# Data without known groups (figure like Figure 7 of the paper): the diabetes data.  Path 2 finds no subgroups, so
# the figure shows the three subgroups of Path 1 (K = 3 preset).  To add a panel like Figure 8D, pass variables that
# were NOT used in forming the subgroups (for example marker genes or outcomes) with external = data frame.
# Author: Xiaohua Douglas Zhang.  Date: December 1, 2026.
library(ssmdkmeans)
d <- load_example("diabetes")                    # 442 patients, seven measurements, no known groups
rep <- ssmd_report(d$X, name = "Diabetes", K_preset = 3, B = 60, cores = parallel::detectCores(),
                   outdir = "report_diabetes")
rep$tables$J_path

# your own data, e.g. a CSV file with a column "group" (or no such column):
#   df <- read.csv("my_data.csv")
#   ssmd_report(df, groups = "group", name = "My data")                 # with known groups
#   ssmd_report(df, name = "My data", external = outcomes)              # without known groups
