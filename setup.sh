# wget https://kuaicv.synology.me/weights/watermark-cert/outputs.zip
# unzip outputs.zip
# rm outputs.zip

echo "Downloading and extracting nerf_synthetic dataset..."
mkdir data && cd data
wget https://kuaicv.synology.me/datasets/nerf_synthetic.zip
unzip nerf_synthetic.zip
rm nerf_synthetic.zip
cd ..
