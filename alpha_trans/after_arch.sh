#!/bin/sh
# After a9_kd: three more students under 10M on the same data and steps, to choose the shape by speed and accuracy.
#   a9_nd   6+2, FFN 1024, no dropout             what dropout costs a small model (MobileNMT reports about 2 BLEU)
#   m10    12+2, FFN 512,  no dropout             MobileNMT's 10 MB shape: depth in the encoder, narrow FFN
#   m9     12+1, FFN 512 (decoder 1024), no dropout   one decoder layer, as in Edinburgh's efficiency-task students
cd ~/mt
P=/opt/ai/venv/bin/python
until [ -f after_kd.done ]; do sleep 30; done
COMMON="--data $HOME/mt/student/v8k_envit5 --max_steps 45000 --hours 4 --compile 1 --d 256 --heads 4 --dropout 0 --parts kd_envi:1,kd_vien:1,real_envi:1,real_vien:1,gen_envi:1,gen_vien:1"
$P train_student.py --name a9_nd $COMMON --enc 6 --dec 2 --ff 1024 > a9_nd.log 2>&1
$P train_student.py --name m10 $COMMON --enc 12 --dec 2 --ff 512 > m10.log 2>&1
$P train_student.py --name m9 $COMMON --enc 12 --dec 1 --ff 512 --dec_ff 1024 > m9.log 2>&1
echo ARCH_DONE > after_arch.done
