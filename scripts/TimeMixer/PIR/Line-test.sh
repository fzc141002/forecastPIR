if [ ! -d "./logs" ]; then
    mkdir ./logs
fi

if [ ! -d "./logs/LongForecasting" ]; then
    mkdir ./logs/LongForecasting
fi
seq_len=14
model_name=PIR

root_path_name=/media/cfs/luohao163/test_aiflow2/PIR/dataset/line_seqdata/
data_path_name=train_seq_data
data_name=line

for pred_len in 1 # 192 336 720
do
    /opt/conda/bin/python -u run.py \
      --is_training 2 \
      --root_path $root_path_name \
      --data_path $data_path_name \
      --model_id $model_name'_'$seq_len'_'$pred_len \
      --model $model_name \
      --backbone TimeMixer \
      --data $data_name \
      --features MS \
      --seq_len $seq_len \
      --pred_len $pred_len \
      --enc_in 3 \
      --c_out 3 \
      --e_layers 2 \
      --d_model 16 \
      --d_ff 32 \
      --down_sampling_layers 3 \
      --down_sampling_method avg \
      --down_sampling_window 2 \
      --dropout 0.2 \
      --channel_independence 1 \
      --refine_d_model 128 \
      --refine_d_ff 128 \
      --refine_layers 1 \
      --refine_lr 1e-4 \
      --retrieval_num 50 \
      --des 'Exp_test' \
      --train_epochs 20 \
      --gpu 1 \
      --itr 1 --batch_size 128 --learning_rate 0.0001 >logs/LongForecasting/TimeMixer/$model_name'_Line_test_'$seq_len'_'$pred_len.log
done