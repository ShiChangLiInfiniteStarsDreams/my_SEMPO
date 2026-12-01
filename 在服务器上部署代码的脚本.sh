# 注意：在本地终端执行，不是在服务器上
# 排除掉本地 venv、缓存等无用/平台不兼容的目录
rsync -avz --exclude '.venv' --exclude '__pycache__' --exclude '.idea' \
  /Users/lishichang/Documents/有改进思路的序列优化repo/SEMPO-main/ \
  lishichang@211.87.232.179:~/SEMPO-main/