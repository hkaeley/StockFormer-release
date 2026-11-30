from dataset import Dataset
from argparse import ArgumentParser
import torch
from tqdm import tqdm
from model import StockFormer, lstm, StockFormerEncoder, Stockformer_GCN, StockFormer_N_TGT, StockFormer_N_TGT_FINBERT_BACKPROP, StockFormer_FINBERT_BACKPROP, Stockformer_GCN_Finbert_Backprop, Base_GCN
import numpy as np
import sys, os
from pathlib import Path
import wandb 
from sklearn.metrics import r2_score
#TODO: Make dataloader for train, test so you can take advantage of batches later

class Trainer():
    def __init__(self, args):
        self.args = args
        self.epoch_idx = self.args.epochs
        if self.args.log_wandb == "True":
            wandb.init(project=self.args.wandb_project, entity=self.args.wandb_entity) 
    
    def build_dataset(self):
        windowed = False
        if self.args.windowed_dataset == "True":
            windowed = True

        raw_text = False            
        if self.args.raw_text == "True":
            raw_text = True

        if self.args.load_dataset == "True":
            self.dataset = Dataset(self.args.dataset_file_path, self.args.finbert_path, normalize=True, num_prev_days = self.args.num_prev_days, windowed=windowed, load = True, raw_text=raw_text)
            self.dataset = self.dataset.load(self.args.dataset_load_path)
            if "raw_text" not in self.dataset.__dict__:
                self.dataset.raw_text = False #this only happens for old pkls tht were created before raw_text implementation
        else:
            self.dataset = Dataset(self.args.dataset_file_path, self.args.finbert_path, normalize=True, num_prev_days = self.args.num_prev_days, windowed=windowed, raw_text=raw_text)
            self.dataset.save(self.args.dataset_save_path)
            

    def split_dataset(self):
        if self.args.raw_text == "True":
            self.train_data_x, self.test_data_x, self.train_data_y, self.test_data_y = self.dataset.split_dataset_raw_text(self.args.norm_data)

        else:
            self.train_data_x, self.test_data_x, self.train_data_y, self.test_data_y = self.dataset.split_dataset(self.args.norm_data)

    def build_model(self):
        #input == 4 days with 10 feat each == (4,10) input
        feature_size = 10
        masking = False
        if self.args.masking == "True":
            masking = True
        if self.args.model == "stockformer":
            self.model = StockFormer(input_dim= feature_size, transformer_input_dim=self.args.embedding_output_dim, output_dim=1, num_heads = self.args.num_heads, num_encoder_layers = self.args.num_layers, num_decoder_layers = self.args.num_layers, dropout_p = self.args.dropout_p, masking=masking, num_prev_days = self.args.num_prev_days, device= self.args.device) #this shld be number of features
        elif self.args.model == "stockformer_finbert_backprop":
            self.model = StockFormer_FINBERT_BACKPROP(input_dim= feature_size, transformer_input_dim=self.args.embedding_output_dim, output_dim=1, num_heads = self.args.num_heads, num_encoder_layers = self.args.num_layers, num_decoder_layers = self.args.num_layers, dropout_p = self.args.dropout_p, masking=masking, num_prev_days = self.args.num_prev_days, device= self.args.device, unfreeze_layers=self.args.unfreeze_layers) #this shld be number of features
        elif self.args.model == "stockformer_gcn":
            self.model = Stockformer_GCN(input_dim= feature_size, transformer_input_dim=self.args.embedding_output_dim, output_dim=1, num_heads = self.args.num_heads, num_encoder_layers = self.args.num_layers, num_decoder_layers = self.args.num_layers, dropout_p = self.args.dropout_p, masking=masking, num_prev_days = self.args.num_prev_days, gcn_input_channels = self.args.gcn_input_channels, gcn_output_channels = self.args.gcn_output_channels, gcn_layers = self.args.gcn_layers, device= self.args.device,
            graph_operation=self.args.graph_operation) #this shld be number of features
        elif self.args.model == "stockformer_encoder":
            self.model = StockFormerEncoder(input_dim = feature_size, transformer_encoder_input_dim=self.args.embedding_output_dim, output_dim=1, num_heads = self.args.num_heads, num_encoder_layers = self.args.num_layers, dropout_p = self.args.dropout_p, num_prev_days = self.args.num_prev_days)#this shld be number of features
        elif self.args.model == "lstm":
            bider = False
            if self.args.bidirectional == "True":
                bider = True
            self.model = lstm(input_dim=10, lstm_input_dim = self.args.embedding_output_dim, lstm_hidden_size = self.args.lstm_hidden_size, lstm_num_layers = self.args.num_layers, output_dim = 1, bidirectional = bider,  num_prev_days = self.args.num_prev_days, device= self.args.device)
        elif self.args.model == "stockformer_n_tgt":
            self.model = StockFormer_N_TGT(input_dim= feature_size, transformer_input_dim=self.args.embedding_output_dim, output_dim=1, num_heads = self.args.num_heads, num_encoder_layers = self.args.num_layers, num_decoder_layers = self.args.num_layers, dropout_p = self.args.dropout_p, masking=masking, num_prev_days = self.args.num_prev_days, device= self.args.device
            ,decoder_output_length = self.args.decoder_output_length) #this shld be number of features
        elif self.args.model == "stockformer_n_tgt_finbert_backprop":
            self.model = StockFormer_N_TGT_FINBERT_BACKPROP(input_dim= feature_size, transformer_input_dim=self.args.embedding_output_dim, output_dim=1, num_heads = self.args.num_heads, num_encoder_layers = self.args.num_layers, num_decoder_layers = self.args.num_layers, dropout_p = self.args.dropout_p, masking=masking, num_prev_days = self.args.num_prev_days, device= self.args.device
            ,decoder_output_length = self.args.decoder_output_length, unfreeze_layers=self.args.unfreeze_layers) #this shld be number of features
        elif self.args.model == "stockformer_gcn_finbert_backprop":
            self.model = Stockformer_GCN_Finbert_Backprop(input_dim= feature_size, transformer_input_dim=self.args.embedding_output_dim, output_dim=1, num_heads = self.args.num_heads, num_encoder_layers = self.args.num_layers, num_decoder_layers = self.args.num_layers, dropout_p = self.args.dropout_p, masking=masking, num_prev_days = self.args.num_prev_days, gcn_input_channels = self.args.gcn_input_channels, gcn_output_channels = self.args.gcn_output_channels, gcn_layers = self.args.gcn_layers, device= self.args.device,
            graph_operation=self.args.graph_operation, unfreeze_layers=self.args.unfreeze_layers)
        elif self.args.model == "base_gcn":
            self.model = Base_GCN(num_prev_days = self.args.num_prev_days, gcn_input_channels = self.args.gcn_input_channels, gcn_output_channels = self.args.gcn_output_channels, gcn_layers = self.args.gcn_layers, device= self.args.device,
            graph_operation=self.args.graph_operation)
        self.model = self.model.to(self.args.device)

    def train(self):
        if self.args.optimizer == "SGD":
            self.optimizer = torch.optim.SGD(self.model.parameters(), lr=float(self.args.learning_rate)) 
        elif self.args.optimizer == "Adam":
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=float(self.args.learning_rate)) 
        else:
            raise ValueError("Optimizer arg not recognized")
        
        if self.args.loss_func == "cross_entropy":
            self.loss_function = torch.nn.CrossEntropyLoss()
        elif self.args.loss_func == "mse": #want to use mse for regression
            self.loss_function = torch.nn.MSELoss()

        tqdm_bar = tqdm(range(self.args.epochs))

        if self.args.test == "True": #include last epoch as well
            torch.cuda.empty_cache()
            self.evaluate()   
            torch.cuda.empty_cache()


        for epoch_idx in tqdm_bar:
            self.epoch_idx = epoch_idx
            self.model.train() 
            for i in range(0, len(self.train_data_x), self.args.batch_size): # iterate through batches of the dataset
                self.optimizer.zero_grad() #reset opitmizer

                batch_index = i + self.args.batch_size if i + self.args.batch_size <= len(self.train_data_x) else len(self.train_data_x)
                input = self.train_data_x[i:batch_index] #load training batch
                label = self.train_data_y[i:batch_index]
    
                self.optimizer.zero_grad()


                #all the ways the data is configured below must be changed to account for hte fact that now input is basically multiple previous inputs
                    #and ground truth is now multiple ground truths
                    
                #reduce dims of tgt and groundtruth and expected maybe?
                ground_truth = np.array([[day["open"]] for day in label]) #want to predict opening price (1 x batch_size)
                ground_truth = torch.from_numpy(ground_truth).float().to(self.args.device)
                if self.dataset.raw_text:
                    src = np.array([[[day["ticker"], day["open"], day["high"], day["low"], day["close"], day["rsi"], day["ema"], day["sma"], day["macd"], day["headline_sentiment_score"]] for day in entry] for entry in input])
                    #cannot have string and float pytorch tensors so much use raw np array as input (transform to tensor after embedding received)
                else:
                    src = np.array([[[day["ticker"], day["open"], day["high"], day["low"], day["close"], day["rsi"], day["ema"], day["sma"], day["macd"], day["headline_sentiment_score"]] for day in entry] for entry in input])
                    src = torch.from_numpy(src).float().to(self.args.device)
        
                if self.args.model in ["stockformer",  "stockformer_gcn", "stockformer_finbert_backprop", "stockformer_gcn_finbert_backprop"]:
                    tgt = np.array([[[day["open"]] for day in entry] for entry in input])
                    tgt = torch.from_numpy(tgt).float().to(self.args.device)
                    ground_truth = torch.cat((tgt[:,1:], ground_truth.unsqueeze(2)), dim=1)
                    # expected = np.concatenate((tgt[1:], ground_truth))
                    # expected = torch.from_numpy(expected).float().to(self.args.device)
                    output = self.model(src, tgt) #how to pass in input?  
                        #dont need date for input, ticker name will use one hot encoding
                    #import pdb; pdb.set_trace()
                elif self.args.model in ["stockformer_encoder", "base_gcn", "lstm"]:
                    output = self.model(src) 
                    if self.args.model == "base_gcn":
                      tgt = np.array([[[day["open"]] for day in entry] for entry in input])
                      tgt = torch.from_numpy(tgt).float().to(self.args.device)
                      ground_truth = torch.cat((tgt[:,1:], ground_truth.unsqueeze(2)), dim=1)
                elif self.args.model in ["stockformer_n_tgt",  "stockformer_n_tgt_finbert_backprop"]:
                    tgt = np.array([[[day["open"]] for day in entry] for entry in input])
                    tgt = torch.from_numpy(tgt).float().to(self.args.device)
                    output = self.model(src, tgt) #output will be only closing for the last day instead of closings of [2,n] days
                loss = self.loss_function(output, ground_truth)

                loss.backward()
                self.optimizer.step()
                tqdm_bar.set_description('Epoch: {:d}, loss_train: {:.4f}'.format(self.epoch_idx, loss.detach().cpu().item()))
                torch.cuda.empty_cache()

            if self.epoch_idx % int(self.args.test_step) == 0 or self.epoch_idx == int(self.args.epochs) - 1: #include last epoch as well
                torch.cuda.empty_cache()
                self.evaluate()   
                torch.cuda.empty_cache()

        self.save_model(True) #save model once done training


    def compute_roc_auc_score(self, y_true, y_pred):
        # if we take any two observations a and b such that a > b, then roc_auc_score is equal to the probability that our model actually ranks a higher than b

        num_same_sign = 0
        num_pairs = 0
        
        for a in range(len(y_true)):
            for b in range(len(y_true)):
                if y_true[a] > y_true[b]: #find pairs of data in which the true value of a is > true value of b
                    num_pairs += 1
                    if y_pred[a] > y_pred[b]: #if predicted value of a is greater then += 1 since we are correct
                        num_same_sign += 1
                    elif y_pred[a] == y_pred[b]: #case in which they are equal
                        num_same_sign += .5
                
        return num_same_sign / num_pairs

    def compute_loss(self, y_true, y_pred):
        agg_loss = 0
        for gt, pred in zip(y_true, y_pred):

            #compute loss
            loss = self.loss_function(pred, gt)
            agg_loss += loss.detach().cpu().item()
        return agg_loss

    def compute_dir_acc(self, y_true, y_pred, x_data):
        correct = 0
        total = 0
        for gt, pred, data in zip(y_true, y_pred, x_data):
            total += 1
            if ((pred > data[-1]['open']) and (gt > data[-1]['open'])):
                correct += 1
            elif ((pred < data[-1]['open']) and (gt < data[-1]['open'])):
                correct += 1
            elif ((pred == data[-1]['open']) and (gt == data[-1]['open'])):
                correct += 1
        return correct/total

    def metrics(self, y_true, y_pred, x_data):
        #compute agg loss
        agg_loss = self.compute_loss(y_true, y_pred)

        #compute auc
        auc = self.compute_roc_auc_score(y_true, y_pred)

        #compute r^2 accuracy

        dir_acc = self.compute_dir_acc(y_true, y_pred, x_data)
        
        return {'agg_loss': agg_loss, 'auc': auc, 'r2': r2_score(y_true, y_pred), 'dir_acc': dir_acc}

 
    def inference(self, x_data, y_data): #use dataloaders here instead once implemented
        agg_loss = 0
        y_pred = []
        y_true = []


        for i in range(0, len(x_data), self.args.batch_size): # iterate through batches of the dataset
            batch_index = i + self.args.batch_size if i + self.args.batch_size <= len(x_data) else len(x_data)
            input = x_data[i:batch_index] #load training batch
            label = y_data[i:batch_index]

            #all the ways the data is configured below must be changed to account for hte fact that now input is basically multiple previous inputs
                #and ground truth is now multiple ground truths
                
            #reduce dims of tgt and groundtruth and expected maybe?
            ground_truth = np.array([[day["open"]] for day in label]) #want to predict opening price (1 x batch_size)
            ground_truth = torch.from_numpy(ground_truth).float().to(self.args.device)
            if self.dataset.raw_text:
                src = np.array([[[day["ticker"], day["open"], day["high"], day["low"], day["close"], day["rsi"], day["ema"], day["sma"], day["macd"], day["headline_sentiment_score"]] for day in entry] for entry in input])
                #cannot have string and float pytorch tensors so much use raw np array as input (transform to tensor after embedding received)
            else:
                src = np.array([[[day["ticker"], day["open"], day["high"], day["low"], day["close"], day["rsi"], day["ema"], day["sma"], day["macd"], day["headline_sentiment_score"]] for day in entry] for entry in input])
                src = torch.from_numpy(src).float().to(self.args.device)

            if self.args.model in ["stockformer",  "stockformer_gcn", "stockformer_finbert_backprop", "stockformer_gcn_finbert_backprop"]:
                tgt = np.array([[[day["open"]] for day in entry] for entry in input])
                tgt = torch.from_numpy(tgt).float().to(self.args.device)
                #ground_truth = torch.cat((tgt[:,1:], ground_truth.unsqueeze(2)), dim=1)
                # expected = np.concatenate((tgt[1:], ground_truth))
                # expected = torch.from_numpy(expected).float().to(self.args.device)
                output = self.model(src, tgt) #how to pass in input?  
                    #dont need date for input, ticker name will use one hot encoding
                #import pdb; pdb.set_trace()
                output = output[:,-1]
                # y_true.append(ground_truth) #use ground truth for appending
                # y_pred.append(output) #take last day of the output becuase that is the only day we care about
            elif self.args.model in ["stockformer_encoder", "base_gcn"]:
                output = self.model(src) 
                # y_true.append(ground_truth)
                output = output[:,-1]
                # y_pred.append(output)
            elif self.args.model == "lstm":
                output = self.model(src) 
                # y_true.append(ground_truth)
                # y_pred.append(output)
            elif self.args.model in ["stockformer_n_tgt",  "stockformer_n_tgt_finbert_backprop"]:
                tgt = np.array([[[day["open"]] for day in entry] for entry in input])
                tgt = torch.from_numpy(tgt).float().to(self.args.device)
                output = self.model(src, tgt) #output will be only closing for the last day instead of closings of [2,n] days
                # y_true.append(ground_truth) #use ground truth for appending
                output = output.squeeze(2)
                # y_pred.append(output) #take last day of the output becuase that is the only day we care about
            else:
                raise ValueError('Model not recognized')
            output = output.detach().cpu()
            ground_truth = ground_truth.detach().cpu()
            for batch in ground_truth:
                for entry in batch:
                    y_true.append(entry)
            for batch in output:
                for entry in batch:
                    y_pred.append(entry)
            torch.cuda.empty_cache()
            
        return self.metrics(y_true, y_pred, x_data)

    '''runs inference on training and testing sets and collects scores''' #only log to wanb during eval since thats only when u get a validation loss
    def evaluate(self):
        self.model.eval()
        if self.args.epochs == 0: #if just doing prediction
            train_results = {}
            print('skipping training set.')
        else:
            train_results = self.inference(self.train_data_x, self.train_data_y)
            train_results.update({'train_avg_loss': train_results["agg_loss"]/len(self.train_data_y)})
            train_results.update({'train_auc': train_results["auc"]})
            train_results.update({'train_r2': train_results["r2"]})
            train_results.update({'train_dir_acc': train_results["dir_acc"]})
            print("train loss: " + str(train_results['train_avg_loss']))
            print("train auc: " + str(train_results['auc']))
            print("train r2: " + str(train_results['r2']))
            print("train dir_acc: " + str(train_results['dir_acc']))

        val_results = self.inference(self.test_data_x, self.test_data_y)
        val_results.update({'test_avg_loss': val_results["agg_loss"]/len(self.test_data_y)})
        val_results.update({'val_auc': val_results["auc"]})
        val_results.update({'val_r2': val_results["r2"]})
        val_results.update({'val_dir_acc': val_results["dir_acc"]})
        print("val loss: " + str(val_results['test_avg_loss']))
        print("val auc: " + str(val_results['auc']))
        print("val r2: " + str(val_results['r2']))
        print("val dir_acc: " + str(val_results['dir_acc']))

        #train_results.update({'epoch': self.epoch_idx})
        val_results.update({'epoch': self.epoch_idx})

        #combine train and val results into one to make logging easier
        #   only log both during inference
        val_results.update(train_results)
        if self.args.log_wandb == "True":
            wandb.log(val_results)
        else:
            print(val_results)


    def save_model(self, is_best=False):
        if is_best:
            saved_path = Path(self.args.model_save_directory + self.args.model_save_file).resolve()
        else:
            saved_path = Path(self.args.model_save_directory + self.args.model_save_file).resolve()
        os.makedirs(os.path.dirname(saved_path), exist_ok=True)
        torch.save({
            'epoch': self.epoch_idx,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            #'loss': self.metrics.best_val_loss,
        }, str(saved_path))
        with open(os.path.dirname(saved_path) + "/model_parameters.txt", "w+") as f:
            f.write(str(self.args.__dict__))
            f.write('\n')
            f.write(str(' '.join(sys.argv)))
        print("Model saved.")


    '''Function to load the model, optimizer, scheduler.'''
    def load_model(self):
        saved_path = Path(self.args.model_load_path).resolve()
        if saved_path.exists():
            self.build_model()
            if self.args.optimizer == "SGD":
              self.optimizer = torch.optim.SGD(self.model.parameters(), lr=float(self.args.learning_rate)) 
            elif self.args.optimizer == "Adam":
              self.optimizer = torch.optim.Adam(self.model.parameters(), lr=float(self.args.learning_rate)) 
            else:
              raise ValueError("Optimizer arg not recognized")  
            torch.cuda.empty_cache()
            checkpoint = torch.load(str(saved_path), map_location="cpu")
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.epoch_idx = checkpoint['epoch']
            #self.metrics.best_val_loss = checkpoint['loss']
            self.model.to(self.args.device)
            self.model.eval()
        else:
            raise FileNotFoundError("model load path does not exist.")
        print("Model loaded from file.")



if __name__ == "__main__":
        ap = ArgumentParser(description='The parameters for training.')
        ap.add_argument('--dataset_file_path', type=str, default="data.csv", help="The path defining location of indicator dataset.")
        ap.add_argument('--windowed_dataset', type=str, default="False", help="Perform sliding window on dataset.")
        ap.add_argument('--load_dataset', type=str, default="False", help="Load dataset pkl.")
        ap.add_argument('--dataset_load_path', type=str, default="5_day.pkl", help="The path defining location to load dataset object from.")
        ap.add_argument('--dataset_save_path', type=str, default="5_day.pkl", help="The path defining location to save dataset object to.")
        ap.add_argument('--raw_text', type=str, default="False", help="Extract Raw Headline or Sentiment Embedding")


        
        ap.add_argument('--finbert_path', type=str, default="ProsusAI/finbert", help="The path defining location of Finbert Model for preprocessing.")
        ap.add_argument('--epochs', type=int, default = 25)
        ap.add_argument('--device', type=str, default = "cpu")
        ap.add_argument('--test_step', type=int, default = 5)
        ap.add_argument('--batch_size', type=int, default = 4)
        ap.add_argument('--optimizer', type=str, default = "Adam")
        ap.add_argument('--bidirectional', type=str, default = "False")
        ap.add_argument('--loss_func', type=str, default = "mse")
        ap.add_argument('--learning_rate', type=float, default = 0.0001)
        ap.add_argument('--log_wandb', type=str, default = "False")
        ap.add_argument('--norm_data', type=str, default = "True")

        ap.add_argument('--embedding_output_dim', type=int, default = 512)
        ap.add_argument('--num_layers', type=int, default = 6)
        ap.add_argument('--num_heads', type=int, default = 8)
        ap.add_argument('--dropout_p', type=float, default = 0.1)
        ap.add_argument('--lstm_hidden_size', type=int, default = 10)
        ap.add_argument('--masking', type=str, default = "False")
        ap.add_argument('--hidden_dim1', type=int, default = 100)
        ap.add_argument('--hidden_dim2', type=int, default = 200)
        ap.add_argument('--decoder_output_length', type=int, default = 1)
        ap.add_argument('--num_prev_days', type=int, default = 4) #must be one less than a multiple of 5
        ap.add_argument('--gcn_input_channels', type=int, default = 10)
        ap.add_argument('--gcn_output_channels', type=int, default = 10)
        ap.add_argument('--gcn_layers', type=int, default = 2)
        ap.add_argument('--graph_operation', type=str, default = "GCN")
        ap.add_argument('--unfreeze_layers', type=int, default = 4)

        ap.add_argument('--test', type=str, default = "Test Evaluation Before Training")
        ap.add_argument('--wandb_project', type=str, default = "your-wandb-project")
        ap.add_argument('--wandb_entity', type=str, default = "your-wandb-entity")
        ap.add_argument('--model_save_directory', type=str, default = "saved_models/")
        ap.add_argument('--model_save_file', type=str, default = "model_best_val_loss_.vec.pt")
        ap.add_argument('--model_load_path', type=str, default = "saved_models/model_best_val_loss_.vec.pt")
        ap.add_argument('--load_model', type=bool, default = False)
        ap.add_argument('--model', type=str, default = "stockformer")
        #include more args here if we decide to do ensemble training?


        args = ap.parse_args()
        trainer = Trainer(args)
        trainer.build_dataset()
        trainer.split_dataset()
        trainer.build_model()
        trainer.train()
