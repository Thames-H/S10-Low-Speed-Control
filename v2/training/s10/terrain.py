"""Offline collision fixtures and inspection of the actual SDK course."""
import numpy as np
import mujoco as mj
import xml.etree.ElementTree as ET
import baseline as b
def obstacle(height,kind='step',start=1.4):
    root=ET.fromstring((b.SRC/'mjcf/S10.xml').read_text())
    root.find('compiler').set('meshdir',str((b.SRC/'meshes').resolve()))
    world=root.find('worldbody')
    def box(name,x,width,z,level):
        ET.SubElement(world,'geom',dict(name=name,type='box',pos=f'{x} 0 {level-z/2}',
                size=f'{width/2} 3 {z/2}',friction='1 .01 .01',condim='3',rgba='.60 .64 .67 1'))
    if kind=='step':
        box('curb',start+3.,6.,height,height)
    elif kind=='stairs':
        for i in range(4):
            length=.32 if i<3 else 5.
            box('step'+str(i+1),start+i*.32+length/2,length,(i+1)*height,(i+1)*height)
    elif kind=='beam':
        box('beam',start+.04,.08,height,height)
    elif kind!='flat':
        raise ValueError(kind)
    model=mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    model.opt.timestep=.001
    return model

def ray_profile():
    m=b.load_model('track')
    d=b.initial_state(m,'track')
    d.qpos[0]=30.
    mj.mj_forward(m,d)
    ids=np.empty(1,dtype=np.int32)
    group=np.array([1,0,0,0,0,0],dtype=np.uint8)
    down=np.array([0.,0.,-1.])
    for x in [0.,-.35,-.7]:
        last=-3.
        print('x',x,'  y:m -> terrain z:m')
        row=[]
        for y in np.arange(-2.,12.5,.05):
            z=3.-mj.mj_ray(m,d,np.array([x,y,3.]),down,group,1,-1,ids)
            if abs(z-last)>.025:
                row.append((round(y,2),round(z,3)))
                last=z
        print(row[:35])
if __name__=='__main__':ray_profile()
