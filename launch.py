from pathlib import Path
import os
root=Path(__file__).resolve().parent
os.chdir(root)
os.environ['ZHUSHAN_SIM_ROOT']=root.as_posix()
os.environ['PYTHONUTF8']='1'
from zhushan_env.fpv_game_server import app
if __name__=='__main__':
    import uvicorn
    uvicorn.run(app,host='127.0.0.1',port=18795)
