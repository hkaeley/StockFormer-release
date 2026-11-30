import torch
import torch.nn as nn
import math
from torch_geometric.nn import GCNConv, GATv2Conv
import torch.nn.functional as f
import numpy as np
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from transformers import AutoTokenizer, AutoModelForSequenceClassification

class PositionalEncoding(nn.Module):

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x): 
        """
        Args:
            x: Tensor, shape [seq_len, batch_size, embedding_dim]
        """
        x = torch.permute(x,(1,0,2)) #reshape to shape [seq_len, batch_size, embedding_dim]
        x = x + self.pe[:x.size(0)]
        return torch.permute(self.dropout(x),(1,0,2)) #reshape back to shape [batch_size, seq_len, embedding_dim]


class StockFormer(nn.Module):
    def __init__(self, input_dim, transformer_input_dim=512, output_dim=1, num_heads = 8, num_encoder_layers = 6, num_decoder_layers = 6, dropout_p = 0.1, masking = True, num_prev_days = 4, device = "cpu"):
        super(StockFormer, self).__init__()
        self.model_type = "Transformer"
        self.masking = masking
        #need to transform each days data into one output per day
        self.input = nn.Linear(input_dim, transformer_input_dim)

        self.positional_encoder = PositionalEncoding(d_model=transformer_input_dim, dropout=dropout_p) #Change max_len? to 10?

        self.feature_embedding_layers = []
        for feat in range(num_prev_days):
            self.feature_embedding_layers.append(nn.Linear(input_dim, transformer_input_dim).to(device))

        self.layer_norms = []
        for feat in range(num_prev_days):
            self.layer_norms.append(nn.LayerNorm(transformer_input_dim).to(device))

        self.transformer = nn.Transformer(
            d_model=transformer_input_dim,
            nhead=num_heads,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dropout=dropout_p,
            batch_first = True
        )

        self.out = nn.Linear(transformer_input_dim, output_dim)

    def get_embeddings(self, layer, input):
        return self.layer_norms[layer](self.feature_embedding_layers[layer](input))

   
    def forward(self, src, tgt):
        #([4,10])
        embeddings = None
        for layer in range(len(self.feature_embedding_layers)):
            if layer == 0:
                embeddings = self.get_embeddings(layer,src[:,layer,:].unsqueeze(1)) 
            else:
                embeddings = torch.cat((embeddings, self.get_embeddings(layer,src[:,layer,:].unsqueeze(1))), dim=1)

        src = self.positional_encoder(embeddings) 

        #mask tgt since that is input into the decoder

        #([4,4,512])
        
        tgt = self.positional_encoder(tgt)
        if self.masking:
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(len(tgt))
            output = self.transformer(src, tgt, tgt_mask=tgt_mask) #unsqueeze because i am not using batches right now (1 batch basically means that i need to unsqueeze)
        else:
            output = self.transformer(src, tgt) #unsqueeze because i am not using batches right now (1 batch basically means that i need to unsqueeze)
           
        return self.out(output)


class StockFormerEncoder(nn.Module):
    def __init__(self, input_dim, transformer_encoder_input_dim=512, output_dim=1, num_heads = 8, num_encoder_layers = 6, dropout_p = 0.1, num_prev_days = 4):
        super(StockFormerEncoder, self).__init__()
        self.model_type = "TransformerEncoder"

        self.feature_embedding_layers = []
        for feat in range(num_prev_days):
            self.feature_embedding_layers.append(nn.Linear(input_dim, transformer_encoder_input_dim))

        self.positional_encoder = PositionalEncoding(d_model=transformer_encoder_input_dim, dropout=dropout_p) #Change max_len? to 10?

        transformer_encoder_layer = nn.TransformerEncoderLayer(d_model=transformer_encoder_input_dim, nhead=num_heads)

        self.transformer_encoder = torch.nn.TransformerEncoder(transformer_encoder_layer, num_encoder_layers)

        self.out = nn.Linear(transformer_encoder_input_dim, output_dim)


   
    def forward(self, src):
        embeddings = None
        for layer in range(len(self.feature_embedding_layers)):
            if layer == 0:
                embeddings = self.feature_embedding_layers[layer](src[layer]).unsqueeze(dim=0) #might break if batch learning introduced
            else:
                embeddings = torch.cat((embeddings, self.feature_embedding_layers[layer](src[layer]).unsqueeze(dim=0)), dim=0)

        src = self.positional_encoder(embeddings) 
        
        output = self.transformer_encoder(src.unsqueeze(axis=1)) #unsqueeze because i am not using batches right now (1 batch basically means that i need to unsqueeze)
           
        return self.out(output.squeeze())


class attn_lstm():
    pass

class lstm(nn.Module):
    def __init__(self, input_dim, lstm_input_dim = 100, lstm_hidden_size = 10, lstm_num_layers = 1, output_dim = 1, bidirectional = False, num_prev_days = 4, device = "cpu"):
        super(lstm, self).__init__()
        self.model_type = "LSTM"
        self.feature_embedding_layers = []
        for feat in range(num_prev_days):
            self.feature_embedding_layers.append(nn.Linear(input_dim, lstm_input_dim).to(device))
        self.lstm = nn.LSTM(input_size = lstm_input_dim, hidden_size = lstm_hidden_size, num_layers = lstm_num_layers, bidirectional = bidirectional,
        batch_first = True) 
        bider = 1
        if bidirectional == True:
            bider = 2
        self.out = nn.Linear(lstm_hidden_size * bider, output_dim) #since using lstm layer's final hidden states
    
    def forward(self,input):
        embeddings = None
        for layer in range(len(self.feature_embedding_layers)):
            if layer == 0:
                embeddings = self.feature_embedding_layers[layer](input[:,layer,:]).unsqueeze(dim=1) #might break if batch learning introduced
            else:
                embeddings = torch.cat((embeddings, self.feature_embedding_layers[layer](input[:,layer,:]).unsqueeze(dim=1)), dim=1)

        output, (hidden, cell) = self.lstm(embeddings) #lstm input = (length of seq,  lstm_input dim)

        output = output[:, -1, :] #use last lstm layer's final hidden state
        output = self.out(output) 
        return output


class Stockformer_GCN(nn.Module):
    def __init__(self,
    input_dim, transformer_input_dim=512, output_dim=1, num_heads = 8, num_encoder_layers = 6, num_decoder_layers = 6, dropout_p = 0.1, masking = True, num_prev_days = 4,
    gcn_input_channels = 10, gcn_output_channels = 10, gcn_layers = 2, device = "cpu", graph_operation = "GCN"):
        super(Stockformer_GCN, self).__init__()
        self.device = device
        self.model_type = "Transformer_GCN"
        self.masking = masking
        #need to transform each days data into one output per day
        self.input = nn.Linear(input_dim, transformer_input_dim)

        self.positional_encoder = PositionalEncoding(d_model=transformer_input_dim, dropout=dropout_p) #Change max_len? to 10?

        self.feature_embedding_layers = []
        for feat in range(num_prev_days):
            self.feature_embedding_layers.append(nn.Linear(input_dim, transformer_input_dim).to(device))

        self.layer_norms = []
        for feat in range(num_prev_days):
            self.layer_norms.append(nn.LayerNorm(transformer_input_dim).to(device))

        self.transformer = nn.Transformer(
            d_model=transformer_input_dim,
            nhead=num_heads,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dropout=dropout_p,
            batch_first= True
        )

        self.graph_node_embedding_layers = []
        for feat in range(num_prev_days):
            self.graph_node_embedding_layers.append(nn.Linear(9, gcn_input_channels).to(device)) #input_dim-1 since we dnt want to include sentiment scores
                                                              #9 because we have 9 features minus the sentiments score
        self.graph_layer_norms = []
        for feat in range(num_prev_days):
            self.graph_layer_norms.append(nn.LayerNorm(gcn_input_channels).to(device)) 

        self.gcn = []
        self.graph_operation = graph_operation
        if graph_operation == "GCN":
            graph_op = GCNConv
        elif graph_operation == "GAT":
            graph_op = GATv2Conv
        for feat in range(gcn_layers):
            if feat == 0:
                if graph_operation == "GCN":
                  self.gcn.append(graph_op(gcn_input_channels, gcn_output_channels).to(device))
                elif graph_operation == "GAT":
                  self.gcn.append(graph_op(gcn_input_channels, gcn_output_channels, edge_dim = 1).to(device)) #edge_dim = 1 for pygeo batch implementatoin
            else:
                if graph_operation == "GCN":
                  self.gcn.append(graph_op(gcn_output_channels, gcn_output_channels).to(device))
                elif graph_operation == "GAT":
                  self.gcn.append(graph_op(gcn_output_channels, gcn_output_channels, edge_dim =1).to(device))
                   # self.gcn = nn.Sequential(*self.gcn) #nn.sequential doesnt support multiple inputs

        # self.gcn = nn.Sequential(*self.gcn) #nn.sequential doesnt support multiple inputs

        self.transformer_out = nn.Linear(transformer_input_dim, 1)

        self.gcn_out = nn.Linear(gcn_output_channels, 1)

        self.final_out = nn.Linear(in_features = 2, out_features = 1)
        self.num_prev_days = num_prev_days


    #remember these embeddings are calculated for each nth day in a batch at a time
    # ie all 1st days in batch get their embeddings calculated then all 2nd, etc..
    def get_edge_embeddings(self, input, type_of_edge = "sentiment_scores"):
        #returns shape [batch_size, edge_embedding_size]
        if type_of_edge == "sentiment_scores":
            # return f.softmax(input[-1]) #return last column which is the sentiment score
            #return input[:,-1], this is for batch learning
            if self.graph_operation == "GCN":
                return f.relu(input[:,-1]).unsqueeze(1) #need non-neg edge weights for gcn
            elif self.graph_operation == "GAT":
                return input[:,-1].unsqueeze(1)
    
    def get_edge_indicies(self):
        #return what nodes are connected
        #ie [[0,1], [1,2], [2,3], [3,4]] for 4 days to predict 5th
        graph_indices = None
        for node in range(self.num_prev_days-1):
            if node == 0:
                graph_indices = torch.tensor([[0,1]]) #might break if batch learning introduced
            else:
                graph_indices = torch.cat((graph_indices, torch.tensor([[node, node+1]])), dim=0)
        return graph_indices.float()
        

    def get_node_embeddings(self, layer, input, type_of_embedding = "non_sentiment_scores"):
        #returns shape [batch_size, node_embedding_size]
        if type_of_embedding == "non_sentiment_scores":
            return self.graph_layer_norms[layer](self.graph_node_embedding_layers[layer](input[:,:-1])) #return all columns except the last
                                                                                        #this is for batch learning input[:,:-1]
    def get_embeddings(self, layer, input):
        return self.layer_norms[layer](self.feature_embedding_layers[layer](input))

   
    def forward(self, src, tgt):
        #([4,10])
        embeddings = None
        for layer in range(len(self.feature_embedding_layers)):
            if layer == 0:
                embeddings = self.get_embeddings(layer,src[:,layer,:].unsqueeze(1))
            else:
                embeddings = torch.cat((embeddings, self.get_embeddings(layer,src[:,layer,:].unsqueeze(1))), dim=1)

        original_src = src
        src = self.positional_encoder(embeddings) 

        #mask tgt since that is input into the decoder

        #([4,4,512])
        
        tgt = self.positional_encoder(tgt)
        if self.masking:
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(len(tgt))
            transformer_output = self.transformer(src, tgt, tgt_mask=tgt_mask) #unsqueeze because i am not using batches right now (1 batch basically means that i need to unsqueeze)
        else:
            transformer_output = self.transformer(src, tgt) #unsqueeze because i am not using batches right now (1 batch basically means that i need to unsqueeze)
           
        transformer_output =  self.transformer_out(transformer_output)

        #currently the graph has directional edges
        graph_node_embeddings = None  #shape = [batch_size, num_nodes, node_embedding_size]
        for layer in range(len(self.graph_node_embedding_layers)):
            if layer == 0:
                graph_node_embeddings = self.get_node_embeddings(layer,original_src[:,layer,:]).unsqueeze(1)#might break if batch learning introduced
            else:
                graph_node_embeddings = torch.cat((graph_node_embeddings, self.get_node_embeddings(layer,original_src[:,layer,:]).unsqueeze(1)), dim=1)

        graph_edge_embeddings = None #shape = [batch_size, num_edges, edge_embedding_size]
        for layer in range(len(self.graph_node_embedding_layers)-1):
            if layer == 0:
                graph_edge_embeddings = self.get_edge_embeddings(original_src[:,layer+1,:]).unsqueeze(1) - self.get_edge_embeddings(original_src[:,layer,:]).unsqueeze(1) #might break if batch learning introduced
            else:
                graph_edge_embeddings = torch.cat((graph_edge_embeddings, self.get_edge_embeddings(original_src[:,layer+1,:]).unsqueeze(1)-self.get_edge_embeddings(original_src[:,layer,:]).unsqueeze(1)), dim=1)


        graph_indices = self.get_edge_indicies()
        graph_indices = graph_indices.permute(1,0).long().to(self.device)

        #match shape of indices to batch size
        graph_indices = graph_indices.unsqueeze(0) 
        graph_indices = graph_indices.expand(graph_node_embeddings.shape[0],-1,-1) #expand first dim depending on batch_size
        
        graph_node_embeddings = graph_node_embeddings.to(self.device)
        graph_edge_embeddings = graph_edge_embeddings.to(self.device)

        for gcn_layer in self.gcn:

            data_list = []
            for batch in range(graph_node_embeddings.shape[0]):
                data_list.append(Data(x=graph_node_embeddings[batch], edge_index = graph_indices[batch], edge_attr = graph_edge_embeddings[batch])) #create data list with one entry per batch

            loader = DataLoader(data_list, batch_size=graph_node_embeddings.shape[0]) #create pygeo custom dataloader with datalist
            for batch in loader:
                loader = batch #the first and only batch

            if self.graph_operation == "GCN":
                graph_node_embeddings = gcn_layer(x = loader.x, edge_index = loader.edge_index, edge_weight = loader.edge_attr) #attr == weight in Data
            elif self.graph_operation == "GAT":
                graph_node_embeddings = gcn_layer(x = loader.x, edge_index = loader.edge_index, edge_attr = loader.edge_attr)
            graph_node_embeddings = torch.reshape(graph_node_embeddings, (graph_indices.shape[0], self.num_prev_days, graph_node_embeddings.shape[1])) #reshape to be (batch_size, prev_days, graph_node_embeddings)

            
        graph_node_embeddings = self.gcn_out(graph_node_embeddings)

        #import pdb; pdb.set_trace() #so does this output x-channel embedding per node? == n-1 embeddings. if so, shldnt i put two lins here?
            #1st one converts x-channels to 1 so that we only have one embedding per node (n-1 total)
            #second one basically converts these n-1 embeddings into the node embedding for the final day (nth day)

            #is this even a valid way to do node embedding prediction?
            #the n-1th day's sentiment score isnt used as an edge so thats kinda a loss of info
            #WAIT THIS ISNT NODE PREDICITON, ITS JUST DOING CONV ON A GRAPH SO IT EXTRACTS LATENT FEATURES JUST LIKE IMAGE BASED CNNS
            #   THEREFORE JUST LIKE IN REGULAR IMAGE BASED CNNS, WE SHLD INCLUDE THOSE TWO NN LINEAR LAYERS MENTIONED ABOVE
            # cld also try to reduct output gcn dim so that we are basically reducing dim of data????

        graph_node_embeddings = torch.cat((graph_node_embeddings, transformer_output), dim=2) #concat both types of outputs
            #here we concat tran
            #wait are u using tgt and src correctly??
        return self.final_out(graph_node_embeddings)



class Base_GCN(nn.Module):
    def __init__(self,  num_prev_days = 4, gcn_input_channels = 10, gcn_output_channels = 10, gcn_layers = 2, device = "cpu", graph_operation = "GCN"):
        super(Base_GCN, self).__init__()
        self.device = device
        self.model_type = "Transformer_GCN"
        #need to transform each days data into one output per day

        self.graph_node_embedding_layers = []
        for feat in range(num_prev_days):
            self.graph_node_embedding_layers.append(nn.Linear(9, gcn_input_channels).to(device)) #input_dim-1 since we dnt want to include sentiment scores
                                                              #9 because we have 9 features minus the sentiments score
        self.graph_layer_norms = []
        for feat in range(num_prev_days):
            self.graph_layer_norms.append(nn.LayerNorm(gcn_input_channels).to(device)) 

        self.gcn = []
        self.graph_operation = graph_operation
        if graph_operation == "GCN":
            graph_op = GCNConv
        elif graph_operation == "GAT":
            graph_op = GATv2Conv
        for feat in range(gcn_layers):
            if feat == 0:
                if graph_operation == "GCN":
                  self.gcn.append(graph_op(gcn_input_channels, gcn_output_channels).to(device))
                elif graph_operation == "GAT":
                  self.gcn.append(graph_op(gcn_input_channels, gcn_output_channels, edge_dim = 1).to(device)) #edge_dim = 1 for pygeo batch implementatoin
            else:
                if graph_operation == "GCN":
                  self.gcn.append(graph_op(gcn_output_channels, gcn_output_channels).to(device))
                elif graph_operation == "GAT":
                  self.gcn.append(graph_op(gcn_output_channels, gcn_output_channels, edge_dim =1).to(device))
                   # self.gcn = nn.Sequential(*self.gcn) #nn.sequential doesnt support multiple inputs

        # self.gcn = nn.Sequential(*self.gcn) #nn.sequential doesnt support multiple inputs


        self.gcn_out = nn.Linear(gcn_output_channels, 1)

        self.final_out = nn.Linear(in_features = 2, out_features = 1)
        self.num_prev_days = num_prev_days


    #remember these embeddings are calculated for each nth day in a batch at a time
    # ie all 1st days in batch get their embeddings calculated then all 2nd, etc..
    def get_edge_embeddings(self, input, type_of_edge = "sentiment_scores"):
        #returns shape [batch_size, edge_embedding_size]
        if type_of_edge == "sentiment_scores":
            # return f.softmax(input[-1]) #return last column which is the sentiment score
            #return input[:,-1], this is for batch learning
            if self.graph_operation == "GCN":
                return f.relu(input[:,-1]).unsqueeze(1) #need non-neg edge weights for gcn
            elif self.graph_operation == "GAT":
                return input[:,-1].unsqueeze(1)
    
    def get_edge_indicies(self):
        #return what nodes are connected
        #ie [[0,1], [1,2], [2,3], [3,4]] for 4 days to predict 5th
        graph_indices = None
        for node in range(self.num_prev_days-1):
            if node == 0:
                graph_indices = torch.tensor([[0,1]]) #might break if batch learning introduced
            else:
                graph_indices = torch.cat((graph_indices, torch.tensor([[node, node+1]])), dim=0)
        return graph_indices.float()
        

    def get_node_embeddings(self, layer, input, type_of_embedding = "non_sentiment_scores"):
        #returns shape [batch_size, node_embedding_size]
        if type_of_embedding == "non_sentiment_scores":
            return self.graph_layer_norms[layer](self.graph_node_embedding_layers[layer](input[:,:-1])) #return all columns except the last
                                                                                        #this is for batch learning input[:,:-1]
   
    def forward(self, src):
        original_src = src

        #currently the graph has directional edges
        graph_node_embeddings = None  #shape = [batch_size, num_nodes, node_embedding_size]
        for layer in range(len(self.graph_node_embedding_layers)):
            if layer == 0:
                graph_node_embeddings = self.get_node_embeddings(layer,original_src[:,layer,:]).unsqueeze(1)#might break if batch learning introduced
            else:
                graph_node_embeddings = torch.cat((graph_node_embeddings, self.get_node_embeddings(layer,original_src[:,layer,:]).unsqueeze(1)), dim=1)

        graph_edge_embeddings = None #shape = [batch_size, num_edges, edge_embedding_size]
        for layer in range(len(self.graph_node_embedding_layers)-1):
            if layer == 0:
                graph_edge_embeddings = self.get_edge_embeddings(original_src[:,layer+1,:]).unsqueeze(1) - self.get_edge_embeddings(original_src[:,layer,:]).unsqueeze(1) #might break if batch learning introduced
            else:
                graph_edge_embeddings = torch.cat((graph_edge_embeddings, self.get_edge_embeddings(original_src[:,layer+1,:]).unsqueeze(1)-self.get_edge_embeddings(original_src[:,layer,:]).unsqueeze(1)), dim=1)

        graph_indices = self.get_edge_indicies()
        graph_indices = graph_indices.permute(1,0).long().to(self.device)

        #match shape of indices to batch size
        graph_indices = graph_indices.unsqueeze(0) 
        graph_indices = graph_indices.expand(graph_node_embeddings.shape[0],-1,-1) #expand first dim depending on batch_size
        
        graph_node_embeddings = graph_node_embeddings.to(self.device)
        graph_edge_embeddings = graph_edge_embeddings.to(self.device)

        for gcn_layer in self.gcn:

            data_list = []
            for batch in range(graph_node_embeddings.shape[0]):
                data_list.append(Data(x=graph_node_embeddings[batch], edge_index = graph_indices[batch], edge_attr = graph_edge_embeddings[batch])) #create data list with one entry per batch

            loader = DataLoader(data_list, batch_size=graph_node_embeddings.shape[0]) #create pygeo custom dataloader with datalist
            for batch in loader:
                loader = batch #the first and only batch

            if self.graph_operation == "GCN":
                graph_node_embeddings = gcn_layer(x = loader.x, edge_index = loader.edge_index, edge_weight = loader.edge_attr) #attr == weight in Data
            elif self.graph_operation == "GAT":
                graph_node_embeddings = gcn_layer(x = loader.x, edge_index = loader.edge_index, edge_attr = loader.edge_attr)
            graph_node_embeddings = torch.reshape(graph_node_embeddings, (graph_indices.shape[0], self.num_prev_days, graph_node_embeddings.shape[1])) #reshape to be (batch_size, prev_days, graph_node_embeddings)

        return self.gcn_out(graph_node_embeddings)


class StockFormer_N_TGT(nn.Module):
    def __init__(self, input_dim, transformer_input_dim=512, output_dim=1, num_heads = 8, num_encoder_layers = 6, num_decoder_layers = 6, dropout_p = 0.1, masking = True, num_prev_days = 4, device = "cpu",
    decoder_output_length = 1):
        super(StockFormer_N_TGT, self).__init__()
        self.model_type = "StockFormer_N_TGT"
        self.masking = masking
        #need to transform each days data into one output per day
        self.input = nn.Linear(input_dim, transformer_input_dim)
        self.decoder_output_length = decoder_output_length

        self.positional_encoder = PositionalEncoding(d_model=transformer_input_dim, dropout=dropout_p) #Change max_len? to 10?

        self.feature_embedding_layers = []
        for feat in range(num_prev_days):
            self.feature_embedding_layers.append(nn.Linear(input_dim, transformer_input_dim).to(device))

        self.layer_norms = []
        for feat in range(num_prev_days):
            self.layer_norms.append(nn.LayerNorm(transformer_input_dim).to(device))

        self.transformer = nn.Transformer(
            d_model=transformer_input_dim,
            nhead=num_heads,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dropout=dropout_p,
            batch_first=True
        )

        self.out = nn.Linear(transformer_input_dim, output_dim)

    def get_embeddings(self, layer, input):
        return self.layer_norms[layer](self.feature_embedding_layers[layer](input))

    def forward(self, src, tgt):
        #([4,10])
        embeddings = None
        for layer in range(len(self.feature_embedding_layers)):
            if layer == 0:
                embeddings = self.get_embeddings(layer,src[:,layer,:].unsqueeze(1)) 
            else:
                embeddings = torch.cat((embeddings, self.get_embeddings(layer,src[:,layer,:].unsqueeze(1))), dim=1)

        src = self.positional_encoder(embeddings) 

        #mask tgt since that is input into the decoder

        #([4,4,512])
        
        tgt = self.positional_encoder(tgt)
        if self.masking:
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(len(tgt))
            output = self.transformer(src,tgt, tgt_mask=tgt_mask) #unsqueeze because i am not using batches right now (1 batch basically means that i need to unsqueeze)
        else:
            output = self.transformer(src,tgt) #unsqueeze because i am not using batches right now (1 batch basically means that i need to unsqueeze)
        
        output = output[:,len(output)-self.decoder_output_length: len(output), :] 

        return self.out(output)



class StockFormer_N_TGT_FINBERT_BACKPROP(nn.Module):
    def __init__(self, input_dim, transformer_input_dim=512, output_dim=1, num_heads = 8, num_encoder_layers = 6, num_decoder_layers = 6, dropout_p = 0.1, masking = True, num_prev_days = 4, device = "cpu",
    decoder_output_length = 1, unfreeze_layers = 4):
        self.device = device
        super(StockFormer_N_TGT_FINBERT_BACKPROP, self).__init__()
        self.stockformer_n_tgt = StockFormer_N_TGT(input_dim, transformer_input_dim=transformer_input_dim, output_dim=output_dim, num_heads = num_heads, num_encoder_layers = num_encoder_layers, num_decoder_layers = num_decoder_layers, dropout_p = dropout_p, masking = masking, num_prev_days = num_prev_days, device = device,
            decoder_output_length = decoder_output_length)

        self.word_tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
        self.finbert_model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert")

        finbert_bert_encoder = [i for i in next(self.finbert_model.children()).children()][1]
        finbert_bert_encoder_modules = [i for i in finbert_bert_encoder.children()][0] #12 total layers

        # prev_encoder_trainable_params = sum(p.numel() for p in finbert_bert_encoder_modules.parameters() if p.requires_grad)

        for layer in range(0, len(finbert_bert_encoder_modules)-unfreeze_layers): #freeze all but last four layers
          for i in finbert_bert_encoder_modules[layer].parameters():
            i.requires_grad = False


    def get_embeddings(self, layer, input):
        return self.layer_norms[layer](self.feature_embedding_layers[layer](input))


    def get_finbert_output_batch(self, list_of_text):
        finbert_intermediate_values = torch.tensor([]).to(self.device)
        for text in list_of_text:
            text_embedding = self.word_tokenizer(text, return_tensors='pt')['input_ids'].to(self.device)
            #send input tokens in bert model & corresponding nn.linear output which will be final sentiment score
            if text_embedding.shape[1] > 512: #huggingface berts have sequence limit of 512
                text_embedding = text_embedding[:,:50]
            
            finbert_output = torch.softmax(self.finbert_model(text_embedding).logits, 1) #must softmax the logits
            sentiment_score = finbert_output[0][0] - finbert_output[0][1]
            finbert_intermediate_values = torch.cat((finbert_intermediate_values, sentiment_score.unsqueeze(0)), axis=0)

        return finbert_intermediate_values

    def get_finbert_output(self, batches_of_text):
      intermediate_values = torch.tensor([]).to(self.device)
      for batch in batches_of_text:
        output = self.get_finbert_output_batch(batch)
        intermediate_values = torch.cat((intermediate_values, output.unsqueeze(0)), axis=0)
      return intermediate_values

   
    def forward(self, src, tgt):
        #([4,10])

        #GET SENTIMENT SCORE FIRST 
        text = src[:,:,-1] #the last elements for all rows should be the raw text
        text = self.get_finbert_output(text).float().to(self.device) #might need to do np.expand_dims(text, 1)
        src = torch.from_numpy(src[:,:,:9].astype(float)).float().to(self.device)
        src = torch.cat((src, text.unsqueeze(2)),dim=2) #concat old src without raw text with the new text embeddings
        
        return self.stockformer_n_tgt(src,tgt)


class StockFormer_FINBERT_BACKPROP(nn.Module):
    def __init__(self, input_dim, transformer_input_dim=512, output_dim=1, num_heads = 8, num_encoder_layers = 6, num_decoder_layers = 6, 
                 dropout_p = 0.1, masking = True, num_prev_days = 4, device = "cpu", unfreeze_layers = 4):
        super(StockFormer_FINBERT_BACKPROP, self).__init__()
        self.model_type = "StockFormer_FINBERT_BACKPROP"
        self.device = device
        self.stockformer = StockFormer(input_dim, transformer_input_dim=transformer_input_dim, output_dim=output_dim, num_heads = num_heads, num_encoder_layers = num_encoder_layers, num_decoder_layers = num_decoder_layers, 
            dropout_p = dropout_p, masking = masking, num_prev_days = num_prev_days, device = device)

        self.word_tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
        self.finbert_model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert")

        finbert_bert_encoder = [i for i in next(self.finbert_model.children()).children()][1]
        finbert_bert_encoder_modules = [i for i in finbert_bert_encoder.children()][0] #12 total layers

        # prev_encoder_trainable_params = sum(p.numel() for p in finbert_bert_encoder_modules.parameters() if p.requires_grad)

        for layer in range(0, len(finbert_bert_encoder_modules)-unfreeze_layers): #freeze all but last four layers
          for i in finbert_bert_encoder_modules[layer].parameters():
            i.requires_grad = False


    def get_embeddings(self, layer, input):
        return self.layer_norms[layer](self.feature_embedding_layers[layer](input))


    def get_finbert_output_batch(self, list_of_text):
        finbert_intermediate_values = torch.tensor([]).to(self.device)
        for text in list_of_text:
            text_embedding = self.word_tokenizer(text, return_tensors='pt')['input_ids'].to(self.device)
            #send input tokens in bert model & corresponding nn.linear output which will be final sentiment score
            if text_embedding.shape[1] > 512: #huggingface berts have sequence limit of 512
                text_embedding = text_embedding[:,:50]
            
            finbert_output = torch.softmax(self.finbert_model(text_embedding).logits, 1) #must softmax the logits
            sentiment_score = finbert_output[0][0] - finbert_output[0][1]
            finbert_intermediate_values = torch.cat((finbert_intermediate_values, sentiment_score.unsqueeze(0)), axis=0)

        return finbert_intermediate_values

    def get_finbert_output(self, batches_of_text):
      intermediate_values = torch.tensor([]).to(self.device)
      for batch in batches_of_text:
        output = self.get_finbert_output_batch(batch)
        intermediate_values = torch.cat((intermediate_values, output.unsqueeze(0)), axis=0)
      return intermediate_values

   
    def forward(self, src, tgt):
        #([4,10])

        #GET SENTIMENT SCORE FIRST 
        text = src[:,:,-1] #the last elements for all rows should be the raw text
        text = self.get_finbert_output(text).float().to(self.device) #might need to do np.expand_dims(text, 1)
        src = torch.from_numpy(src[:,:,:9].astype(float)).float().to(self.device)
        src = torch.cat((src, text.unsqueeze(2)),dim=2) #concat old src without raw text with the new text embeddings
        self.src = src
        return self.stockformer(src,tgt)


class Stockformer_GCN_Finbert_Backprop(nn.Module):
    def __init__(self,
    input_dim, transformer_input_dim=512, output_dim=1, num_heads = 8, num_encoder_layers = 6, num_decoder_layers = 6, dropout_p = 0.1, masking = True, num_prev_days = 4,
    device = "cpu", gcn_input_channels = 10, gcn_output_channels = 10, gcn_layers = 2, graph_operation = "GCN", unfreeze_layers = 4):
        super(Stockformer_GCN_Finbert_Backprop, self).__init__()
        self.stockformer_finbert_backprop = StockFormer_FINBERT_BACKPROP(input_dim, transformer_input_dim=transformer_input_dim, output_dim=output_dim, num_heads = num_heads, num_encoder_layers = num_encoder_layers, num_decoder_layers = num_decoder_layers, dropout_p = dropout_p, masking = masking, num_prev_days = num_prev_days,
            device = device, unfreeze_layers = unfreeze_layers)
        self.stockformer_gcn = Stockformer_GCN(input_dim, transformer_input_dim=transformer_input_dim, output_dim=output_dim, num_heads = num_heads, num_encoder_layers = num_encoder_layers, num_decoder_layers = num_decoder_layers, dropout_p = dropout_p, masking = masking, num_prev_days = num_prev_days,
            device = device, gcn_input_channels = gcn_input_channels, gcn_output_channels = gcn_output_channels, gcn_layers = gcn_layers, graph_operation = graph_operation)
        self.final_out = nn.Linear(in_features = 2, out_features = 1)

    def forward(self, src, tgt):
        transformer_output = self.stockformer_finbert_backprop(src,tgt)
        src = self.stockformer_finbert_backprop.src #use final src created by finbert stockformer model
        graph_node_embeddings = self.stockformer_gcn(src,tgt)
        graph_node_embeddings = torch.cat((graph_node_embeddings, transformer_output), dim=2) #concat both types of outputs
        
        return self.final_out(graph_node_embeddings)