wget https://kuaicv.synology.me/weights/watermark-cert/outputs.zip
unzip outputs.zip

mkdir data && cd data
wget https://kuaicv.synology.me/weights/watermark-cert/nerf_synthetic.zip
unzip nerf_synthetic.zip
cd ..
