if [ ! -d "./logs" ]; then
    mkdir ./logs
fi

if [ ! -d "./logs/LongForecasting" ]; then
    mkdir ./logs/LongForecasting
fi
seq_len=14
model_name=TimeMixer

root_path_name=./dataset/line_seqdata/
data_path_name=train_seq_data_dense__X.csv
data_name=line

for pred_len in 1 #192 336 720
do
    python -u run.py \
      --is_training 1 \
      --root_path $root_path_name \
      --data_path $data_path_name \
      --model_id $model_name'_'$seq_len'_'$pred_len \
      --model $model_name \
      --backbone $model_name \
      --data $data_name \
      --features MS \
      --seq_len $seq_len \
      --pred_len $pred_len \
      --enc_in 3 \
      --c_out 3 \
      --e_layers 2 \
      --d_model 16 \
      --d_ff 32 \
      --dropout 0.2 \
      --channel_independence 0 \
      --des 'Exp' \
      --train_epochs 10 \
      --down_sampling_layers 3 \
      --down_sampling_method avg \
      --down_sampling_window 2 \
      --gpu 0 \
      --itr 1 --batch_size 256 --learning_rate 0.001 >logs/LongForecasting/$model_name/'line_'$seq_len'_'$pred_len.log
done