#!/system/bin/sh
# Runs every Cyveyl test on the Quest 3 from /data/local/tmp/cyveyl-q3. The tests look for shaders at
# the Windows paths compiled into them (<build-host-path>): relative paths here, extracted below.
B=/data/local/tmp/cyveyl-q3
cd $B || exit 1
mkdir -p tmp logs
export TMPDIR=$B/tmp
for t in bin/cyveyl_*; do
  n=$(basename $t)
  chmod +x $t
  start=$(date +%s)
  ./$t > logs/$n.log 2>&1
  code=$?
  end=$(date +%s)
  case $code in
    0) r=PASSED ;;
    77) r=SKIPPED ;;
    *) r="FAILED($code)" ;;
  esac
  echo "$n $r $((end - start))s"
done
