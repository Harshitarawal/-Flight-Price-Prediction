"""Flight Price Prediction — Entry Point"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

data_path = os.path.join('data', 'flight_prices.csv')
if not os.path.exists(data_path):
    print("⚙️  Generating sample dataset...")
    exec(open(os.path.join('data', 'generate_data.py')).read())

from model import main
main()
