from collections import defaultdict
from random import random
from stat import FILE_ATTRIBUTE_NO_SCRUB_DATA
import requests
import csv
import json
import datetime as dt
import os
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification
import sklearn
import numpy as np

import sys
# sys.path.insert(1, 'finBERT/finbert')
sys.path.append('finBERT/finbert')
from finbert import predict

from collections import defaultdict

import nltk
nltk.download('punkt')

from collections import defaultdict
import pickle as pkl



class Dataset_Parser():
    def __init__(self, args):
        self.args = args
        # API keys are read from environment variables so no secrets are committed.
        # export EOD_API_KEY=... and STOCKNEWS_API_KEY=... before running.
        self.indictator_api_key = os.environ.get("EOD_API_KEY", "")
        self.news_api_key = os.environ.get("STOCKNEWS_API_KEY", "")

    def extract_data(self):
       #         headlines = requests.get(f"https://eodhistoricaldata.com/api/news?api_token={self.api_key}&s={ticker_symbol}.US&from={str(start_date)}&to={str(end_date)}&offset=0&limit={self.args.limit}")
        FAANGS = ["FB", "AMZN", "AAPL", "NFLX", "GOOG"] #TODO: change fb to meta if need to recalculate stock api data.csv file
        header = ["Date", "Ticker", "Open", "High", "Low", "Close", "RSI", "EMA", "SMA", "MACD", "Top Ranked Headline"]
        start_date = dt.date(2019,3,18) #first possible date for new api
        end_date = dt.date(2022,2,18)
        with open(self.args.indicator_data_file_path, 'w', newline="") as f:
            # create the csv writer
            writer = csv.writer(f)
            # write header the csv file
            writer.writerow(header)
            for company in FAANGS:
                #all in ascending order by default

                ohlcs = requests.get(f"https://eodhistoricaldata.com/api/eod/{company}.US?api_token={self.indictator_api_key}&from={str(start_date)}&to={str(end_date)}&fmt=json") #open, high, low, close
                list_of_ohlcs = json.loads(ohlcs.text)
                
                #using 4 day periods (business days), try using two weeks instead next?
                rmis = requests.get(f"https://eodhistoricaldata.com/api/technical/{company}.US?fmt=json&api_token={self.indictator_api_key}&function=rsi&from=2019-03-12&period=4&to={str(end_date)}") #start 3-12 to start receiving data on 3-18
                list_of_rmis = json.loads(rmis.text)
                
                emas = requests.get(f"https://eodhistoricaldata.com/api/technical/{company}.US?fmt=json&api_token={self.indictator_api_key}&function=ema&from=2019-03-13&period=4&to={str(end_date)}") #start 3-13 to start receiving data on 3-18
                list_of_emas = json.loads(emas.text)
        
                smas = requests.get(f"https://eodhistoricaldata.com/api/technical/{company}.US?fmt=json&api_token={self.indictator_api_key}&function=sma&from=2019-03-13&period=4&to={str(end_date)}") #start 3-12 to start receiving data on 3-18
                list_of_smas = json.loads(smas.text)

                #default period
                macds = requests.get(f"https://eodhistoricaldata.com/api/technical/{company}.US?fmt=json&api_token={self.indictator_api_key}&function=macd&from=2019-01-29&to={str(end_date)}") #start 1-29 to start receiving data on 3-18
                list_of_macds = json.loads(macds.text)

                row = []
                for day in tqdm(range(len(list_of_ohlcs))): #day = {date, open, high, low, close}
                    date = list_of_ohlcs[day]["date"].split("-")
                    date = "".join([date[1], date[2], date[0]])
                    headline = requests.get(f"https://stocknewsapi.com/api/v1?tickers={company}&items=1&token={self.news_api_key}&sortby=rank&date={date}-{date}")
                    try:
                        headline = json.loads(headline.text)['data'][0]['title']
                    except:
                        headline = "NONE"
                    writer.writerow([list_of_ohlcs[day]["date"], company, list_of_ohlcs[day]["open"], list_of_ohlcs[day]["high"], list_of_ohlcs[day]["low"], list_of_ohlcs[day]["close"], list_of_rmis[day]["rsi"], list_of_emas[day]["ema"], list_of_smas[day]["sma"], list_of_macds[day]["macd"], headline])
        print("Done")

                    
#https://stocknewsapi.com/api/v1?tickers=ndaq&items=1&token=YOUR_STOCKNEWS_API_KEY&sortby=rank&date=03192019-03192019

class Dataset():
    #for now every 5 entires (representing 5 business days) will be one data point
    #   therefore we should have 740 data points

    def __init__(self, dataset_file_path, finbert_path, normalize = True, num_prev_days = 4, windowed = False, load = False, raw_text = False):
        self.num_prev_days = num_prev_days
        finbert_model = AutoModelForSequenceClassification.from_pretrained(finbert_path)
        self.ticker_encodings = {"FB":1, "AMZN":2, "AAPL":3, "NFLX":4, "GOOG":5 }
        self.normalize = normalize
        data_count = defaultdict(int)
        self.raw_text = raw_text
        if load == False:
            if not windowed:
                self.create_data_new(dataset_file_path, finbert_model, data_count)
            else:
                self.create_data_windowed(dataset_file_path, finbert_model, data_count)


    def create_data_windowed(self, dataset_file_path, finbert_model, data_count):
        num_prev_days = self.num_prev_days
        with open(dataset_file_path, mode='r') as infile:
            reader = csv.reader(infile)
            next(reader) #skip the header
            #self.data = defaultdict(list)

            #for now I will just try to predict opening prices
            self.first_n_days = [] #contains elements in the format [{date, ticker, open, ..} * 5], each element/datapoint is a list containing 5 dictionaries representing each day in the 5 day series
            self.last_days = [] #opening prices of the 5th days, each element is 1 day in the form of {date, ticker, open, ..}, we will just use opening price during training for now
            #data_count = 0
            fb_data = []
            amzn_data = []
            aapl_data = []
            nflx_data = []
            goog_data = []

            for i in range(3700):
                data = next(reader)
                if data[1] == "FB":
                    fb_data.append(data)
                elif data[1] == "AMZN":
                    amzn_data.append(data)
                elif data[1] == "AAPL":
                    aapl_data.append(data)
                elif data[1] == "NFLX":
                    nflx_data.append(data)
                elif data[1] == "GOOG":
                    goog_data.append(data)
            
            self.extract_data_from_ticker_lists(fb_data, num_prev_days, data_count, finbert_model)
            self.extract_data_from_ticker_lists(amzn_data, num_prev_days, data_count, finbert_model)
            self.extract_data_from_ticker_lists(aapl_data, num_prev_days, data_count, finbert_model)
            self.extract_data_from_ticker_lists(nflx_data, num_prev_days, data_count, finbert_model)
            self.extract_data_from_ticker_lists(goog_data, num_prev_days, data_count, finbert_model)
            print(data_count)

   
    def extract_data_from_ticker_lists(self, ticker_list, num_prev_days, data_count, finbert_model):
        if len(ticker_list) > 0:
            for j in tqdm(range(len(ticker_list)-(num_prev_days+1) +1)): #sliding window formula, j will be the starting index then
                data_window = ticker_list[j:j+(num_prev_days+1)]
                data_entry = []
                for i in range(num_prev_days): #5 days in each data point
                    data = data_window[i]
                    #pass the headline into finbert and store sentiment score instead of headline
                    #self.data[data_count].append({"date":data[0], "ticker":data[1], "open":data[2], "high":data[3], "low":data[4], "close":data[5], "rsi":data[6], "ema":data[7], "sma":data[8], "macd":data[9], "headline_sentiment":data[10]})
                    #self.data[data_count].append({"date":data[0], "ticker":data[1], "open":data[2], "high":data[3], "low":data[4], "close":data[5], "rsi":data[6], "ema":data[7], "sma":data[8], "macd":data[9], "headline_sentiment_score":sentiment['sentiment_score'].values[0]})
                    if self.raw_text:
                        data_entry.append({"date":data[0], "ticker":self.ticker_encodings[data[1]], "open":float(data[2]), "high":float(data[3]), "low":float(data[4]), "close":float(data[5]), "rsi":float(data[6]), "ema":float(data[7]), "sma":float(data[8]), "macd":float(data[9]), "headline_sentiment_score":data[10]})
                    else:
                        sentiment = predict(data[10],finbert_model, use_gpu=True)
                        data_entry.append({"date":data[0], "ticker":self.ticker_encodings[data[1]], "open":float(data[2]), "high":float(data[3]), "low":float(data[4]), "close":float(data[5]), "rsi":float(data[6]), "ema":float(data[7]), "sma":float(data[8]), "macd":float(data[9]), "headline_sentiment_score":float(sentiment['sentiment_score'].values[0])})
                self.first_n_days.append(data_entry)
                
                data = data_window[-1]
                data_count[data[1]] +=1
                #pass the headline into finbert and store sentiment score instead of headline
                #self.data[data_count].append({"date":data[0], "ticker":data[1], "open":data[2], "high":data[3], "low":data[4], "close":data[5], "rsi":data[6], "ema":data[7], "sma":data[8], "macd":data[9], "headline_sentiment":data[10]})
                if self.raw_text:
                    self.last_days.append({"date":data[0], "ticker":self.ticker_encodings[data[1]], "open":float(data[2]), "high":float(data[3]), "low":float(data[4]), "close":float(data[5]), "rsi":float(data[6]), "ema":float(data[7]), "sma":float(data[8]), "macd":float(data[9]), "headline_sentiment_score":data[10]})
                else:
                    sentiment = predict(data[10],finbert_model, use_gpu=True)
                    self.last_days.append({"date":data[0], "ticker":self.ticker_encodings[data[1]], "open":float(data[2]), "high":float(data[3]), "low":float(data[4]), "close":float(data[5]), "rsi":float(data[6]), "ema":float(data[7]), "sma":float(data[8]), "macd":float(data[9]), "headline_sentiment_score":float(sentiment['sentiment_score'].values[0])})



    def create_data_new(self, dataset_file_path, finbert_model, data_count):
        num_prev_days = self.num_prev_days
        with open(dataset_file_path, mode='r') as infile:
            reader = csv.reader(infile)
            next(reader) #skip the header
            #self.data = defaultdict(list)

            #for now I will just try to predict opening prices
            self.first_n_days = [] #contains elements in the format [{date, ticker, open, ..} * 5], each element/datapoint is a list containing 5 dictionaries representing each day in the 5 day series
            self.last_days = [] #opening prices of the 5th days, each element is 1 day in the form of {date, ticker, open, ..}, we will just use opening price during training for now
            #data_count = 0
            fb_data = []
            amzn_data = []
            aapl_data = []
            nflx_data = []
            goog_data = []

            for i in range(3700):
                data = next(reader)
                if data[1] == "FB":
                    fb_data.append(data)
                elif data[1] == "AMZN":
                    amzn_data.append(data)
                elif data[1] == "AAPL":
                    aapl_data.append(data)
                elif data[1] == "NFLX":
                    nflx_data.append(data)
                elif data[1] == "GOOG":
                    goog_data.append(data)
            
            self.extract_data_from_ticker_lists_not_windowed(fb_data, num_prev_days, data_count, finbert_model)
            self.extract_data_from_ticker_lists_not_windowed(amzn_data, num_prev_days, data_count, finbert_model)
            self.extract_data_from_ticker_lists_not_windowed(aapl_data, num_prev_days, data_count, finbert_model)
            self.extract_data_from_ticker_lists_not_windowed(nflx_data, num_prev_days, data_count, finbert_model)
            self.extract_data_from_ticker_lists_not_windowed(goog_data, num_prev_days, data_count, finbert_model)
            print(data_count)

    def extract_data_from_ticker_lists_not_windowed(self, ticker_list, num_prev_days, data_count, finbert_model):
        if len(ticker_list) > 0:
            for j in tqdm(range(len(ticker_list)//(num_prev_days+1))): #sliding window formula, j will be the starting index then
                data_window = ticker_list[j*num_prev_days+1:(j*num_prev_days+1 + num_prev_days+1 )]
                data_entry = []
                for i in range(num_prev_days): #5 days in each data point
                    data = data_window[i]
                    #pass the headline into finbert and store sentiment score instead of headline
                    #self.data[data_count].append({"date":data[0], "ticker":data[1], "open":data[2], "high":data[3], "low":data[4], "close":data[5], "rsi":data[6], "ema":data[7], "sma":data[8], "macd":data[9], "headline_sentiment":data[10]})
                    
                    if self.raw_text:
                        data_entry.append({"date":data[0], "ticker":self.ticker_encodings[data[1]], "open":float(data[2]), "high":float(data[3]), "low":float(data[4]), "close":float(data[5]), "rsi":float(data[6]), "ema":float(data[7]), "sma":float(data[8]), "macd":float(data[9]), "headline_sentiment_score":data[9]})
                    else:
                        sentiment = predict(data[10],finbert_model, use_gpu=True)
                        #self.data[data_count].append({"date":data[0], "ticker":data[1], "open":data[2], "high":data[3], "low":data[4], "close":data[5], "rsi":data[6], "ema":data[7], "sma":data[8], "macd":data[9], "headline_sentiment_score":sentiment['sentiment_score'].values[0]})
                        data_entry.append({"date":data[0], "ticker":self.ticker_encodings[data[1]], "open":float(data[2]), "high":float(data[3]), "low":float(data[4]), "close":float(data[5]), "rsi":float(data[6]), "ema":float(data[7]), "sma":float(data[8]), "macd":float(data[9]), "headline_sentiment_score":float(sentiment['sentiment_score'].values[0])})
                self.first_n_days.append(data_entry)
                
                data = data_window[-1]
                data_count[data[1]] +=1
                #pass the headline into finbert and store sentiment score instead of headline
                #self.data[data_count].append({"date":data[0], "ticker":data[1], "open":data[2], "high":data[3], "low":data[4], "close":data[5], "rsi":data[6], "ema":data[7], "sma":data[8], "macd":data[9], "headline_sentiment":data[10]})

                if self.raw_text:
                    self.last_days.append({"date":data[0], "ticker":self.ticker_encodings[data[1]], "open":float(data[2]), "high":float(data[3]), "low":float(data[4]), "close":float(data[5]), "rsi":float(data[6]), "ema":float(data[7]), "sma":float(data[8]), "macd":float(data[9]), "headline_sentiment_score":data[10]})
                else:
                    sentiment = predict(data[10],finbert_model, use_gpu=True)
                    self.last_days.append({"date":data[0], "ticker":self.ticker_encodings[data[1]], "open":float(data[2]), "high":float(data[3]), "low":float(data[4]), "close":float(data[5]), "rsi":float(data[6]), "ema":float(data[7]), "sma":float(data[8]), "macd":float(data[9]), "headline_sentiment_score":float(sentiment['sentiment_score'].values[0])})



    def split_dataset_raw_text(self, norm):
        if self.normalize == False:
            return sklearn.model_selection.train_test_split(self.first_n_days, self.last_days, train_size = 0.7, random_state = 42) #split into train and test
        else:
            train_data_x, test_data_x, train_data_y, test_data_y = sklearn.model_selection.train_test_split(self.first_n_days, self.last_days, train_size = 0.7, random_state = 42)

            #normalize training
            train_data_x_scaled = []
            train_data_x_scaled_non_num = []
            train_data_x_raw_text = []
            for day in train_data_x:
                for data in day:
                    non_num_data = [data["date"], data["ticker"]]
                    raw_text = [data["headline_sentiment_score"]]
                    train_data_x_scaled_non_num.append(non_num_data)
                    train_data_x_raw_text.append(raw_text)
                    data_ = [data["open"], data["high"], data["low"], data["close"], data["rsi"], data["ema"], data["sma"], data["macd"]]
                    train_data_x_scaled.append(data_)

            train_data_x_scaled = np.asarray(train_data_x_scaled)
            train_data_x_scaled_non_num = np.asarray(train_data_x_scaled_non_num)
            train_data_x_raw_text = np.asarray(train_data_x_raw_text)

            train_std = train_data_x_scaled.std(axis=0)
            train_mean = train_data_x_scaled.mean(axis=0)
            train_data_x_scaled = (train_data_x_scaled-train_mean)/train_std

            final_scaled_x_train = np.concatenate((train_data_x_scaled_non_num, train_data_x_scaled), axis=1)
            final_scaled_x_train = np.concatenate((final_scaled_x_train, train_data_x_raw_text), axis=1)
            final_train = []
            for set_of_four_days in range(len(final_scaled_x_train)//self.num_prev_days):
                four_days = []
                for i in range(self.num_prev_days):
                    data = final_scaled_x_train[self.num_prev_days*set_of_four_days+i] #TODO: change this if changing days
                    four_days.append({"date":data[0], "ticker":float(data[1]), "open":float(data[2]), "high":float(data[3]), "low":float(data[4]), "close":float(data[5]), "rsi":float(data[6]), "ema":float(data[7]), "sma":float(data[8]), "macd":float(data[9]), "headline_sentiment_score":data[10]})
                final_train.append(four_days)

            #normalize test
            test_data_x_scaled = []
            test_data_x_scaled_non_num = []
            test_data_x_scaled_raw_text = []
            for day in test_data_x:
                for data in day:
                    non_num_data = [data["date"], data["ticker"]]
                    test_data_x_scaled_non_num.append(non_num_data)
                    raw_text = [data["headline_sentiment_score"]]
                    test_data_x_scaled_raw_text.append(raw_text)
                    data_ = [data["open"], data["high"], data["low"], data["close"], data["rsi"], data["ema"], data["sma"], data["macd"]]
                    test_data_x_scaled.append(data_)


            test_data_x_scaled = np.asarray(test_data_x_scaled)
            test_data_x_scaled_non_num = np.asarray(test_data_x_scaled_non_num)
            test_data_x_scaled_raw_text = np.asarray(test_data_x_scaled_raw_text)
            test_data_x_scaled = (test_data_x_scaled-train_mean)/train_std
            final_scaled_x_test = np.concatenate((test_data_x_scaled_non_num, test_data_x_scaled), axis=1)
            final_scaled_x_test = np.concatenate((final_scaled_x_test, test_data_x_scaled_raw_text), axis=1)
            final_test = []

            for set_of_four_days in range(len(final_scaled_x_test)//self.num_prev_days):
                four_days = []
                for i in range(self.num_prev_days):
                    data = final_scaled_x_test[self.num_prev_days*set_of_four_days+i] #TODO: change this if changing days
                    four_days.append({"date":data[0], "ticker":float(data[1]), "open":float(data[2]), "high":float(data[3]), "low":float(data[4]), "close":float(data[5]), "rsi":float(data[6]), "ema":float(data[7]), "sma":float(data[8]), "macd":float(data[9]), "headline_sentiment_score":data[10]})
                final_test.append(four_days)

            #normalize training labels
            train_data_y_scaled = []
            train_data_y_scaled_non_num = []
            train_data_y_scaled_raw_text = []
            for data in train_data_y:
                non_num_data = [data["date"], data["ticker"]]
                train_data_y_scaled_non_num.append(non_num_data)
                raw_text = [data["headline_sentiment_score"]]
                train_data_y_scaled_raw_text.append(raw_text)
                data_ = [data["open"], data["high"], data["low"], data["close"], data["rsi"], data["ema"], data["sma"], data["macd"]]
                train_data_y_scaled.append(data_)

            train_data_y_scaled = np.asarray(train_data_y_scaled)
            train_data_y_scaled_non_num = np.asarray(train_data_y_scaled_non_num)
            train_data_y_scaled_raw_text = np.asarray(train_data_y_scaled_raw_text)

            train_y_std = train_data_y_scaled.std(axis=0)
            train_y_mean = train_data_y_scaled.mean(axis=0)
            train_data_y_scaled = (train_data_y_scaled-train_y_mean)/train_y_std
            final_scaled_y_train = np.concatenate((train_data_y_scaled_non_num, train_data_y_scaled), axis=1)
            final_scaled_y_train = np.concatenate((final_scaled_y_train, train_data_y_scaled_raw_text), axis=1)
            final_train_y = []
            for data in final_scaled_y_train:
                final_train_y.append({"date":data[0], "ticker":float(data[1]), "open":float(data[2]), "high":float(data[3]), "low":float(data[4]), "close":float(data[5]), "rsi":float(data[6]), "ema":float(data[7]), "sma":float(data[8]), "macd":float(data[9]), "headline_sentiment_score":data[10]})

            #normalize test labels
            test_data_y_scaled = []
            test_data_y_scaled_non_num = []
            test_data_y_scaled_raw_text = []
            for data in test_data_y:
                non_num_data = [data["date"], data["ticker"]]
                test_data_y_scaled_non_num.append(non_num_data)
                raw_text = [data["headline_sentiment_score"]]
                test_data_y_scaled_raw_text.append(raw_text)
                data_ = [data["open"], data["high"], data["low"], data["close"], data["rsi"], data["ema"], data["sma"], data["macd"]]
                test_data_y_scaled.append(data_)

            test_data_y_scaled = np.asarray(test_data_y_scaled)
            test_data_y_scaled_non_num = np.asarray(test_data_y_scaled_non_num)
            test_data_y_scaled_raw_text = np.asarray(test_data_y_scaled_raw_text)

            test_data_y_scaled = (test_data_y_scaled-train_y_mean)/train_y_std
            final_scaled_y_test = np.concatenate((test_data_y_scaled_non_num, test_data_y_scaled), axis=1)
            final_scaled_y_test = np.concatenate((final_scaled_y_test, test_data_y_scaled_raw_text), axis=1)
            final_test_y = []
            for data in final_scaled_y_test:
                final_test_y.append({"date":data[0], "ticker":float(data[1]), "open":float(data[2]), "high":float(data[3]), "low":float(data[4]), "close":float(data[5]), "rsi":float(data[6]), "ema":float(data[7]), "sma":float(data[8]), "macd":float(data[9]), "headline_sentiment_score":data[10]})
        
            #convert back into normal dataset form and return

            #normalize labels
            if norm == "True":
                return final_train, final_test, final_train_y, final_test_y
            else:
                # #dont normalize the labels
                return final_train, final_test, train_data_y, test_data_y

    def split_dataset(self, norm):
        if self.normalize == False:
            return sklearn.model_selection.train_test_split(self.first_n_days, self.last_days, train_size = 0.7, random_state = 42) #split into train and test
        else:
            train_data_x, test_data_x, train_data_y, test_data_y = sklearn.model_selection.train_test_split(self.first_n_days, self.last_days, train_size = 0.7, random_state = 42)

            #normalize training
            train_data_x_scaled = []
            train_data_x_scaled_non_num = []
            for day in train_data_x:
                for data in day:
                    non_num_data = [data["date"], data["ticker"]]
                    train_data_x_scaled_non_num.append(non_num_data)
                    data_ = [data["open"], data["high"], data["low"], data["close"], data["rsi"], data["ema"], data["sma"], data["macd"], data["headline_sentiment_score"]]
                    train_data_x_scaled.append(data_)

            train_data_x_scaled = np.asarray(train_data_x_scaled)
            train_data_x_scaled_non_num = np.asarray(train_data_x_scaled_non_num)

            train_std = train_data_x_scaled.std(axis=0)
            train_mean = train_data_x_scaled.mean(axis=0)
            train_data_x_scaled = (train_data_x_scaled-train_mean)/train_std

            final_scaled_x_train = np.concatenate((train_data_x_scaled_non_num, train_data_x_scaled), axis=1)
            final_train = []
            for set_of_four_days in range(len(final_scaled_x_train)//self.num_prev_days):
                four_days = []
                for i in range(self.num_prev_days):
                    data = final_scaled_x_train[self.num_prev_days*set_of_four_days+i] #TODO: change this if changing days
                    four_days.append({"date":data[0], "ticker":float(data[1]), "open":float(data[2]), "high":float(data[3]), "low":float(data[4]), "close":float(data[5]), "rsi":float(data[6]), "ema":float(data[7]), "sma":float(data[8]), "macd":float(data[9]), "headline_sentiment_score":float(data[10])})
                final_train.append(four_days)

            #normalize test
            test_data_x_scaled = []
            test_data_x_scaled_non_num = []
            for day in test_data_x:
                for data in day:
                    non_num_data = [data["date"], data["ticker"]]
                    test_data_x_scaled_non_num.append(non_num_data)
                    data_ = [data["open"], data["high"], data["low"], data["close"], data["rsi"], data["ema"], data["sma"], data["macd"], data["headline_sentiment_score"]]
                    test_data_x_scaled.append(data_)


            test_data_x_scaled = np.asarray(test_data_x_scaled)
            test_data_x_scaled_non_num = np.asarray(test_data_x_scaled_non_num)
            test_data_x_scaled = (test_data_x_scaled-train_mean)/train_std
            final_scaled_x_test = np.concatenate((test_data_x_scaled_non_num, test_data_x_scaled), axis=1)
            final_test = []

            for set_of_four_days in range(len(final_scaled_x_test)//self.num_prev_days):
                four_days = []
                for i in range(self.num_prev_days):
                    data = final_scaled_x_test[self.num_prev_days*set_of_four_days+i] #TODO: change this if changing days
                    four_days.append({"date":data[0], "ticker":float(data[1]), "open":float(data[2]), "high":float(data[3]), "low":float(data[4]), "close":float(data[5]), "rsi":float(data[6]), "ema":float(data[7]), "sma":float(data[8]), "macd":float(data[9]), "headline_sentiment_score":float(data[10])})
                final_test.append(four_days)

            #normalize training labels
            train_data_y_scaled = []
            train_data_y_scaled_non_num = []
            for data in train_data_y:
                non_num_data = [data["date"], data["ticker"]]
                train_data_y_scaled_non_num.append(non_num_data)
                data_ = [data["open"], data["high"], data["low"], data["close"], data["rsi"], data["ema"], data["sma"], data["macd"], data["headline_sentiment_score"]]
                train_data_y_scaled.append(data_)

            train_data_y_scaled = np.asarray(train_data_y_scaled)
            train_data_y_scaled_non_num = np.asarray(train_data_y_scaled_non_num)

            train_y_std = train_data_y_scaled.std(axis=0)
            train_y_mean = train_data_y_scaled.mean(axis=0)
            train_data_y_scaled = (train_data_y_scaled-train_y_mean)/train_y_std
            final_scaled_y_train = np.concatenate((train_data_y_scaled_non_num, train_data_y_scaled), axis=1)
            final_train_y = []
            for data in final_scaled_y_train:
                final_train_y.append({"date":data[0], "ticker":float(data[1]), "open":float(data[2]), "high":float(data[3]), "low":float(data[4]), "close":float(data[5]), "rsi":float(data[6]), "ema":float(data[7]), "sma":float(data[8]), "macd":float(data[9]), "headline_sentiment_score":float(data[10])})

            #normalize test labels
            test_data_y_scaled = []
            test_data_y_scaled_non_num = []
            for data in test_data_y:
                non_num_data = [data["date"], data["ticker"]]
                test_data_y_scaled_non_num.append(non_num_data)
                data_ = [data["open"], data["high"], data["low"], data["close"], data["rsi"], data["ema"], data["sma"], data["macd"], data["headline_sentiment_score"]]
                test_data_y_scaled.append(data_)

            test_data_y_scaled = np.asarray(test_data_y_scaled)
            test_data_y_scaled_non_num = np.asarray(test_data_y_scaled_non_num)

            test_data_y_scaled = (test_data_y_scaled-train_y_mean)/train_y_std
            final_scaled_y_test = np.concatenate((test_data_y_scaled_non_num, test_data_y_scaled), axis=1)
            final_test_y = []
            for data in final_scaled_y_test:
                final_test_y.append({"date":data[0], "ticker":float(data[1]), "open":float(data[2]), "high":float(data[3]), "low":float(data[4]), "close":float(data[5]), "rsi":float(data[6]), "ema":float(data[7]), "sma":float(data[8]), "macd":float(data[9]), "headline_sentiment_score":float(data[10])})
        
            #convert back into normal dataset form and return

            #normalize labels
            if norm == "True":
                return final_train, final_test, final_train_y, final_test_y
            else:
                # #dont normalize the labels
                return final_train, final_test, train_data_y, test_data_y

    def save(self, dataset_save_path):
        with open(dataset_save_path, 'wb') as f:
            pkl.dump(self, f)

    def load(self, dataset_load_path):
        with open(dataset_load_path, 'rb') as f:
            return pkl.load(f)

class Dataset_Loader():
    pass
