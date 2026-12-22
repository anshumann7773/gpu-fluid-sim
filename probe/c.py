# Why are some counters exactly half? Tries different sets of metrics on the same kernels.
import json, os, subprocess, sys, glob
R='/content/r/cuda-profiler'; sys.path.insert(0,R)
from profiler.metrics import METRICS as M
G=M['global_sectors']; U=M['useful_bytes']; T=M['l1_sectors']; I=M['threads_per_instruction']; N=M['instructions']
every=list(dict.fromkeys(M.values()))
no_max=[m for m in every if '.max' not in m]
no_atom_max=[m for m in every if not (m.startswith('lts') and '.max' in m)]
sass=[G,U]
new=['l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum','l1tex__t_sectors_pipe_lsu_mem_local.sum','l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum','l1tex__t_sectors_mem_local.sum','l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum','l1tex__t_requests.sum','lts__t_sectors_srcunit_tex.sum','smsp__inst_executed_op_global_ld.sum','smsp__inst_executed_op_ld_local.sum','smsp__sass_inst_executed_op_global_ld.sum','smsp__sass_inst_executed_op_local_4b.sum','smsp__sass_sectors_mem_local.sum','l1tex__data_bank_reads.sum']
sets={'all':every,'all again':every,'no max':no_max,'no lts max':no_atom_max,'sass only':[T]+sass,'sass first':sass+[m for m in every if m not in sass],
 'sass+cycles max':[T]+sass+[M['cycles_active_most']],'sass+lts max':[T]+sass+[M['atomics_most']],'new':[T]+new,'new+sass':[T]+sass+new}
for name,ms in sets.items():
    for f in glob.glob('/content/c.*'): os.remove(f)
    e=os.environ|dict(CUDA_INJECTION64_PATH=R+'/build/libcollector.so',PROFILER_MODE='counters',PROFILER_OUT='/content/c',PROFILER_METRICS=','.join(ms))
    subprocess.run([R+'/build/slow','scattered_reads','uneven_blocks','many_barriers','few_threads','big_local_array','memory_speed'],env=e)
    r=[json.loads(l) for f in glob.glob('/content/c.*') for l in open(f)]
    print('##',name,[x.get('passes') or x.get('metric') for x in r if x['type']!='counters'])
    for x in r:
        if x['type']=='counters':
            if name.startswith('new'): print('  ',x['name'].split('(')[0],{k.replace('.sum',''):v for k,v in x.items() if k not in('type','name','threads')})
            else: print('  ',x['name'].split('(')[0],round(x[G]/x[T],4),x[U],end=';')
    print(flush=True)
