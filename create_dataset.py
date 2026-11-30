from dataset import Dataset_Parser
from argparse import ArgumentParser



if __name__ == "__main__":
        ap = ArgumentParser(description='The parameters for creating dataset.')
        ap.add_argument('--indicator_data_file_path', type=str, default="data.csv", help="The path defining location of indicator dataset.")
        ap.add_argument('--limit', type=int, default=1, help="How many tweets to scrape per data entry")
        ap.add_argument('--output_file', type=str, default="combined_indicator_tweet_data.csv", help="The path defining location of indicator dataset.")
        #inlcude more args here that would change the periods of the indicator date ie day trading config, long term trading config, etc.

        args = ap.parse_args()
        dp = Dataset_Parser(args)
        dp.extract_data()

