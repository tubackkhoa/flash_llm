export DEBIAN_FRONTEND=noninteractive
apt-get install -y -o Acquire::Retries=3 python3.12-dev
echo "EXIT $?"; ls /usr/include/python3.12/Python.h
