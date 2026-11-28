#!/bin/bash
hostname; date -u
echo "--- clean env"; /usr/bin/curl -sS -o /dev/null -w "%{http_code} ssl_verify=%{ssl_verify_result}\n" --max-time 15 -r 0-0 https://goose-dataset.de/storage/goose_2d_train.zip
source /scratch/work/zhangx29/rellis_semantic_mapping/env.sh > /dev/null 2>&1
echo "--- after env.sh: CURL_CA_BUNDLE=$CURL_CA_BUNDLE SSL_CERT_FILE=$SSL_CERT_FILE SSL_CERT_DIR=$SSL_CERT_DIR LD_LIBRARY_PATH has curl/openssl: $(echo $LD_LIBRARY_PATH | tr ':' '\n' | grep -ciE 'curl|openssl')"
/usr/bin/curl -sS -o /dev/null -w "%{http_code} ssl_verify=%{ssl_verify_result}\n" --max-time 15 -r 0-0 https://goose-dataset.de/storage/goose_2d_train.zip
ldd /usr/bin/curl | grep -E "libcurl|libssl"
