import json,glob
from hallcyl.device import load_device_config,DeviceConfig
DeviceConfig().validate();print('default ok')
for f in sorted(glob.glob('configs_device/*.json')):
    try:load_device_config(f);print('ok',f)
    except Exception as e:print('REJECT',f,e)
