# StockFormer: Support for Stock Trend Prediction Using Transformers and Sentiment Analysis #

This repository accompanies our publication, **"Support for Stock Trend Prediction Using Transformers and Sentiment Analysis"**, presented at the 18th Economics & Finance Conference (London).

📄 **Paper:** https://iises.net/proceedings/18th-economics-finance-conference-london/table-of-content/detail?article=support-for-stock-trend-prediction-using-transformers-and-sentiment-analysis

# Necessary Libraries #
Make sure you have Microsoft Visual C++ 14.0 or greater installed before continuing. You can install that here: https://visualstudio.microsoft.com/visual-cpp-build-tools/

Please make sure you also have python version 3.7.3 as that is what was used for the development of this project. Anything else could be unstable. If you decide to create an Anaconda environment, python 3.7.3 will automatically be installed if you use the env.yaml file we specify below,

We prefer the use of an Anaconda environment as that is how we developed this project, so if you have one, please run "conda env create -f env.yaml" Please be patient as this install could take some time. The Anconda program itself can be downloaded here: https://www.anaconda.com/

Run the "conda activate stockformer" command after installation of Anaconda environment.

If you prefer not to use Anaconda, please just run "pip install -r requirements.txt --user" Please note that your device may already have some of these packages installed and some dependency issues could arise. This is why we recommend using an Anaconda environment.


# Experiment 1: n = 5 days #
python train.py --device cpu --model lstm --bidirectional True --num_layers 2 --lstm_hidden_size 10 --embedding_output_dim 100 --num_prev_days 4

python train.py --device cpu --model stockformer --num_layers 6 --num_heads 8 --dropout_p 0.0 --embedding_output_dim 80 --num_prev_days 4


# Experiment 2: n = 10 days #
python train.py --device cpu --model stockformer --num_layers 6 --num_heads 8 --dropout_p 0.0 --embedding_output_dim 80 --num_prev_days 9

See Paper for Baseline data for this Experiment


# Experiment 3: n = 15 days #
python train.py --device cpu --model stockformer --num_layers 6 --num_heads 8 --dropout_p 0.0 --embedding_output_dim 80 --num_prev_days 15

See Paper for Baseline Data for this Experiment


# Experiment 4: n = 25 days #
python train.py --device cpu --model lstm --bidirectional True --num_layers 2 --lstm_hidden_size 10 --embedding_output_dim 100 --num_prev_days 24

python train.py --device cpu --model stockformer --num_layers 6 --num_heads 8 --dropout_p 0.0 --embedding_output_dim 80 --num_prev_days 24

See Paper for Baseline Data for this Experiment


# Experiment 5: n = 30 days #
python train.py --device cpu --model lstm --bidirectional True --num_layers 2 --lstm_hidden_size 10 --embedding_output_dim 100 --num_prev_days 29

python train.py --device cpu --model stockformer --num_layers 6 --num_heads 8 --dropout_p 0.0 --embedding_output_dim 80 --num_prev_days 29

See Paper for Baseline Data for this Experiment


# Acknoweldgement Section #
Thank you to the FinBert authors for providing their FinBert implementation to be used here for sentiment analysis. Their repository is embedded into ours already, but their GitHub can be found here: https://github.com/ProsusAI/finBERT
