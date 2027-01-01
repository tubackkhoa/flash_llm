export DEBIAN_FRONTEND=noninteractive
apt-get update -o Acquire::Retries=3 && apt-get install -y -o Acquire::Retries=3 g++ build-essential
echo "EXIT $?"; g++ --version | head -1
