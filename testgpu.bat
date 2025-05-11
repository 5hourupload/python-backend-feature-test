# Build and run the test image
docker build -f Dockerfile.cuda-test -t cuda-test .
docker run --gpus all cuda-test