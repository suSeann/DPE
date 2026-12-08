Steps and prerequisites for reproducing these experiments are below.

Ensure python 3.12 is installed on your machine (https://www.python.org/downloads/release/python-3120/)

Commands for windows CMD:

Activate python virtual environment (You don't need to use a virtual environment, however it will keep your libraries cleaner):
/dpe_env/Scripts/activate.bat

Install Torch 2.6.0:
pip install torch --index-url https://download.pytorch.org/whl/cu124

Confirm Cuda is avaliable:
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"

Confirm installation of further dependencies:
pip install "transformers==4.44.2" accelerate bitsandbytes openai google-genai python-dotenv nvidia-ml-py psutil

Edit .env to include the API keys for OpenAI and Google (OPEN_AI_KEY & OPEN_AI_MAIN can be the same key)


Lastly to run the experiments:
python3 run_local.py
python3 run_cloud.py

All output data will be parsed into /results



