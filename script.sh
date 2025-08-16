# Khởi tạo node Bittensor (local)
./scripts/localnet.sh --name local-subtensor 

# Chuyển tiền vào ví của owner, validator và miner
btcli wallet transfer --amount 10000 --wallet.name alice --dest 5DPc4g9MHZbiD9EpfcBn2q6qg3DLy2Va1mHnyV95WB1fsUeJ --subtensor.chain_endpoint ws://127.0.0.1:9945
btcli wallet transfer --amount 10000 --wallet.name alice --dest 5CDmUF8NQ6SWKCmWKZ5eiXoJN9eKdCu6f6qALiuoXLmEkpsb --subtensor.chain_endpoint ws://127.0.0.1:9945  
btcli wallet transfer --amount 10000 --wallet.name alice --dest 5HYKVvpLwr7Ev4BSbDMngNZymxArXzwo9jGar4gPPJMwbwnr --subtensor.chain_endpoint ws://127.0.0.1:9945

# Tạo subnet
btcli subnet create --wallet.name owner --subtensor.chain_endpoint ws://127.0.0.1:9945 

# Xử lý request từ client
python main.py --wallet-name owner --wallet-hotkey default --image_path noisy_invoice.pdf --netuid 2 --network ws://127.0.0.1:9945 --output-image output.png