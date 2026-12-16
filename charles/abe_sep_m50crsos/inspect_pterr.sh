#!/bin/bash
# plot_ptot_error.sh
# Usage: ./plot_ptot_error.sh [datafile] [output.png]
#   defaults: tmp.txt -> ptot_error.png

file="${1:-tmp.txt}"
out="${2:-ptot_error.png}"
out2="${2:-ubc_stats.png}"

grep ptot_error *.out > ${file}

gnuplot <<EOF
set terminal pngcairo size 1000,600
set output "$out"
set title "ptot\\\_error vs time"
set xlabel "time"
set ylabel "ptot\\\_error"
set key off
set grid
set logscale y

# \$6 = value after "6:time", \$14 = value after "14:ptot_error"
plot "< grep QUERY_BC $file" using 4:14 with linespoints pt 7 ps 0.5, "< grep QUERY_BC $file" using 4:20 with linespoints pt 7 ps 0.5
EOF

echo "Wrote $out"

gnuplot <<EOF
set terminal pngcairo size 1000,600
set output "$out2"
set title "avg(comp(u\\\_bc,0)) vs time"
set xlabel "time"
set ylabel "avg(comp(u\\\_bc,0))"
set key off
set grid
set logscale y

# \$6 = value after "6:time", \$16 = value after "16:avg(comp(u\\\_bc,0))"
plot "< grep QUERY_BC $file" using 6:16 with linespoints pt 7 ps 0.5, "< grep QUERY_BC $file" using 6:18 with linespoints pt 7 ps 0.5
EOF

echo "Wrote $out2"

rm tmp.txt
