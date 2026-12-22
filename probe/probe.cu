// Which CUPTI features work on this machine?
#include <cuda_runtime.h>
#include <cuda.h>
#include <cupti.h>
#include <cupti_target.h>
#include <cupti_profiler_target.h>
#include <cupti_profiler_host.h>
#include <cupti_range_profiler.h>
#include <cupti_sass_metrics.h>
#include <cupti_pcsampling.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>
#define P(T,n) T n={T##_STRUCT_SIZE}
static const char* S(CUptiResult r){const char*s="?";cuptiGetResultString(r,&s);return s;}
#define T(call) ([&]{CUptiResult r_=(call); if(r_) printf("  %-50.50s -> %d %s\n",#call,r_,S(r_)); return r_;}())
__global__ void triad(float*a,const float*b,const float*c,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)a[i]=b[i]+2.f*c[i];}
__global__ void math(float*a,int n,int k){int i=blockIdx.x*blockDim.x+threadIdx.x;float x=i*1e-6f;for(int j=0;j<k;j++)x=x*x*.5f+.1f;if(i<n)a[i]=x;}
__global__ void stride(float*a,const float*b,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)a[i]=b[(i*1027LL)%n];}
const int N=1<<24; float *a,*b,*c;
void work(){triad<<<N/256,256>>>(a,b,c,N);math<<<N/256,256>>>(a,N,256);stride<<<N/256,256>>>(a,b,N);cudaDeviceSynchronize();}
void bufReq(uint8_t**p,size_t*s,size_t*m){*s=1<<20;*p=(uint8_t*)aligned_alloc(8,*s);*m=0;}
void bufDone(CUcontext,uint32_t,uint8_t*p,size_t,size_t valid){CUpti_Activity*r=nullptr;while(!cuptiActivityGetNextRecord(p,valid,&r)){
 if(r->kind==CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL||r->kind==CUPTI_ACTIVITY_KIND_KERNEL){auto*k=(CUpti_ActivityKernel10*)r;printf("  kernel %s %.3f ms grid %d block %d regs %d\n",k->name,(k->end-k->start)/1e6,k->gridX,k->blockX,k->registersPerThread);}
 else printf("  record kind %d\n",r->kind);}free(p);}
int main(int argc,char**argv){
 setvbuf(stdout,0,_IONBF,0);
 std::string mode=argc>1?argv[1]:"activity";
 cudaMalloc(&a,N*4);cudaMalloc(&b,N*4);cudaMalloc(&c,N*4);cudaMemset(b,0,N*4);cudaMemset(c,0,N*4);
 CUcontext ctx;cuCtxGetCurrent(&ctx);work();
 printf("== %s\n",mode.c_str());
 if(mode=="activity"){T(cuptiActivityRegisterCallbacks(bufReq,bufDone));T(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));T(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY));work();T(cuptiActivityFlushAll(1));return 0;}
 P(CUpti_Profiler_Initialize_Params,in);T(cuptiProfilerInitialize(&in));
 P(CUpti_Device_GetChipName_Params,cn);T(cuptiDeviceGetChipName(&cn));printf("  chip %s\n",cn.pChipName);
 for(int api=0;api<4;api++){P(CUpti_Profiler_DeviceSupported_Params,d);d.cuDevice=0;d.api=(CUpti_Profiler_API)api;T(cuptiProfilerDeviceSupported(&d));printf("  api %d supported %d arch %d sli %d vgpu %d cc %d\n",api,d.isSupported,d.architecture,d.sli,d.vGpu,d.confidentialCompute);}
 if(mode=="sass"){
  P(CUpti_SassMetrics_GetNumOfMetrics_Params,n);n.pChipName=cn.pChipName;T(cuptiSassMetricsGetNumOfMetrics(&n));std::vector<CUpti_SassMetrics_MetricDetails>m(n.numOfMetrics);
  P(CUpti_SassMetrics_GetMetrics_Params,g);g.pChipName=cn.pChipName;g.numOfMetrics=m.size();g.pMetricsList=m.data();T(cuptiSassMetricsGetMetrics(&g));for(auto&x:m)printf("  M %s | %s\n",x.pMetricName,x.pMetricDescription);
  std::map<uint64_t,std::string> names;std::vector<CUpti_SassMetrics_Config>cfg;for(const char*want:{"smsp__sass_inst_executed","smsp__sass_thread_inst_executed","smsp__sass_sectors_mem_global","smsp__sass_sectors_mem_global_ideal","smsp__sass_inst_executed_op_global_ld"})for(auto&x:m)if(!strcmp(want,x.pMetricName)){cfg.push_back({x.metricId,CUPTI_SASS_METRICS_OUTPUT_GRANULARITY_GPU});names[x.metricId]=want;}
  P(CUpti_SassMetricsSetConfig_Params,sc);sc.numOfMetricConfig=cfg.size();sc.pConfigs=cfg.data();T(cuptiSassMetricsSetConfig(&sc));
  P(CUpti_SassMetricsEnable_Params,e);e.ctx=ctx;e.enableLazyPatching=1;if(T(cuptiSassMetricsEnable(&e)))return 1;
  work();
  P(CUpti_SassMetricsGetDataProperties_Params,p);p.ctx=ctx;T(cuptiSassMetricsGetDataProperties(&p));printf("  records %zu instances %zu\n",p.numOfPatchedInstructionRecords,p.numOfInstances);
  if(p.numOfPatchedInstructionRecords){size_t nr=p.numOfPatchedInstructionRecords;std::vector<CUpti_SassMetrics_Data>d(nr);std::vector<CUpti_SassMetrics_InstanceValue>v(nr*p.numOfInstances*cfg.size());for(size_t i=0;i<nr;i++){d[i].structSize=sizeof(d[i]);d[i].pPriv=0;d[i].pInstanceValues=&v[i*p.numOfInstances*cfg.size()];}
   P(CUpti_SassMetricsFlushData_Params,f);f.ctx=ctx;f.numOfInstances=p.numOfInstances;f.numOfPatchedInstructionRecords=nr;f.pMetricsData=d.data();T(cuptiSassMetricsFlushData(&f));std::map<std::string,uint64_t>tot;for(auto&x:d)for(size_t k=0;k<p.numOfInstances*cfg.size();k++)tot[std::string(x.functionName)+" "+names[x.pInstanceValues[k].metricId]]+=x.pInstanceValues[k].value;for(auto&t:tot)printf("  %s = %lu\n",t.first.c_str(),t.second);}
  P(CUpti_SassMetricsDisable_Params,dd);dd.ctx=ctx;T(cuptiSassMetricsDisable(&dd));return 0;}
 if(mode=="pc"){
  size_t ns=0;CUpti_PCSamplingGetNumStallReasonsParams q={CUpti_PCSamplingGetNumStallReasonsParamsSize};q.ctx=ctx;q.numStallReasons=&ns;
  CUpti_PCSamplingEnableParams e={CUpti_PCSamplingEnableParamsSize};e.ctx=ctx;if(T(cuptiPCSamplingEnable(&e)))return 1;
  T(cuptiPCSamplingGetNumStallReasons(&q));std::vector<uint32_t>ix(ns);std::vector<char>txt(ns*CUPTI_STALL_REASON_STRING_SIZE);std::vector<char*>nm(ns);for(size_t i=0;i<ns;i++)nm[i]=&txt[i*CUPTI_STALL_REASON_STRING_SIZE];
  CUpti_PCSamplingGetStallReasonsParams g={CUpti_PCSamplingGetStallReasonsParamsSize};g.ctx=ctx;g.numStallReasons=ns;g.stallReasonIndex=ix.data();g.stallReasons=nm.data();T(cuptiPCSamplingGetStallReasons(&g));std::map<int,std::string>names;for(size_t i=0;i<ns;i++){names[ix[i]]=nm[i];printf("  R %u %s\n",ix[i],nm[i]);}
  const size_t MP=2000;std::vector<CUpti_PCSamplingPCData>pcs(MP);std::vector<CUpti_PCSamplingStallReason>rs(MP*ns);for(size_t i=0;i<MP;i++){memset(&pcs[i],0,sizeof pcs[i]);pcs[i].size=sizeof(pcs[i]);pcs[i].stallReason=&rs[i*ns];}
  CUpti_PCSamplingData data={sizeof(CUpti_PCSamplingData)};data.collectNumPcs=MP;data.pPcData=pcs.data();
  std::vector<CUpti_PCSamplingConfigurationInfo>ci;auto add=[&](CUpti_PCSamplingConfigurationAttributeType t){CUpti_PCSamplingConfigurationInfo x={};x.attributeType=t;ci.push_back(x);return &ci.back();};ci.reserve(8);
  add(CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_COLLECTION_MODE)->attributeData.collectionModeData.collectionMode=CUPTI_PC_SAMPLING_COLLECTION_MODE_KERNEL_SERIALIZED;
  add(CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_SAMPLING_PERIOD)->attributeData.samplingPeriodData.samplingPeriod=12;
  auto*sr=add(CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_STALL_REASON);sr->attributeData.stallReasonData.stallReasonCount=ns;sr->attributeData.stallReasonData.pStallReasonIndex=ix.data();
  add(CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_SAMPLING_DATA_BUFFER)->attributeData.samplingDataBufferData.samplingDataBuffer=&data;
  CUpti_PCSamplingConfigurationInfoParams cp={CUpti_PCSamplingConfigurationInfoParamsSize};cp.ctx=ctx;cp.numAttributes=ci.size();cp.pPCSamplingConfigurationInfo=ci.data();T(cuptiPCSamplingSetConfigurationAttribute(&cp));
  work();
  CUpti_PCSamplingDisableParams dd={CUpti_PCSamplingDisableParamsSize};dd.ctx=ctx;T(cuptiPCSamplingDisable(&dd));
  printf("  samples %lu dropped %lu pcs %zu nonuser %lu\n",data.totalSamples,data.droppedSamples,data.totalNumPcs,data.nonUsrKernelsTotalSamples);
  std::map<std::string,uint64_t>t;for(size_t i=0;i<data.totalNumPcs&&i<MP;i++)for(size_t k=0;k<pcs[i].stallReasonCount;k++)t[std::string(pcs[i].functionName)+" "+names[pcs[i].stallReason[k].pcSamplingStallReasonIndex]]+=pcs[i].stallReason[k].samples;for(auto&x:t)printf("  %s = %lu\n",x.first.c_str(),x.second);
  return 0;}
 if(mode=="range"){
  P(CUpti_Profiler_GetCounterAvailability_Params,av);av.ctx=ctx;T(cuptiProfilerGetCounterAvailability(&av));std::vector<uint8_t>avi(av.counterAvailabilityImageSize);av.pCounterAvailabilityImage=avi.data();T(cuptiProfilerGetCounterAvailability(&av));
  P(CUpti_Profiler_Host_Initialize_Params,h);h.profilerType=CUPTI_PROFILER_TYPE_RANGE_PROFILER;h.pChipName=cn.pChipName;h.pCounterAvailabilityImage=avi.data();if(T(cuptiProfilerHostInitialize(&h)))return 1;
  if(argc>2)for(int t=0;t<3;t++){P(CUpti_Profiler_Host_GetBaseMetrics_Params,b);b.pHostObject=h.pHostObject;b.metricType=(CUpti_MetricType)t;cuptiProfilerHostGetBaseMetrics(&b);for(size_t k=0;k<b.numMetrics;k++){P(CUpti_Profiler_Host_GetMetricProperties_Params,p);p.pHostObject=h.pHostObject;p.pMetricName=b.ppMetricNames[k];cuptiProfilerHostGetMetricProperties(&p);printf("  B %d %s | %s | %s\n",t,b.ppMetricNames[k],p.pDescription?p.pDescription:"",p.pDimUnit?p.pDimUnit:"");}}
  std::vector<const char*>m={"dram__read_bytes.sum","dram__write_bytes.sum","dram__throughput.avg.pct_of_peak_sustained_elapsed","gpu__time_duration.sum","sm__throughput.avg.pct_of_peak_sustained_elapsed","lts__t_sectors_lookup_hit.sum","lts__t_sectors.sum","smsp__cycles_active.avg","smsp__issue_active.avg"};
  std::vector<const char*>ok;for(auto x:m){P(CUpti_Profiler_Host_ConfigAddMetrics_Params,q);q.pHostObject=h.pHostObject;q.ppMetricNames=&x;q.numMetrics=1;CUptiResult r=cuptiProfilerHostConfigAddMetrics(&q);printf("  add %s %s\n",x,S(r));if(!r)ok.push_back(x);}
  P(CUpti_Profiler_Host_GetConfigImageSize_Params,cs);cs.pHostObject=h.pHostObject;T(cuptiProfilerHostGetConfigImageSize(&cs));std::vector<uint8_t>img(cs.configImageSize);P(CUpti_Profiler_Host_GetConfigImage_Params,gi);gi.pHostObject=h.pHostObject;gi.configImageSize=img.size();gi.pConfigImage=img.data();T(cuptiProfilerHostGetConfigImage(&gi));
  P(CUpti_Profiler_Host_GetNumOfPasses_Params,np);np.configImageSize=img.size();np.pConfigImage=img.data();T(cuptiProfilerHostGetNumOfPasses(&np));printf("  passes %zu\n",np.numOfPasses);
  P(CUpti_RangeProfiler_Enable_Params,en);en.ctx=ctx;if(T(cuptiRangeProfilerEnable(&en)))return 1;
  P(CUpti_RangeProfiler_GetCounterDataSize_Params,ds);ds.pRangeProfilerObject=en.pRangeProfilerObject;ds.pMetricNames=ok.data();ds.numMetrics=ok.size();ds.maxNumOfRanges=16;ds.maxNumRangeTreeNodes=16;T(cuptiRangeProfilerGetCounterDataSize(&ds));std::vector<uint8_t>cd(ds.counterDataSize);
  P(CUpti_RangeProfiler_CounterDataImage_Initialize_Params,ci);ci.pRangeProfilerObject=en.pRangeProfilerObject;ci.counterDataSize=cd.size();ci.pCounterData=cd.data();T(cuptiRangeProfilerCounterDataImageInitialize(&ci));
  P(CUpti_RangeProfiler_SetConfig_Params,sc);sc.pRangeProfilerObject=en.pRangeProfilerObject;sc.configSize=img.size();sc.pConfig=img.data();sc.counterDataImageSize=cd.size();sc.pCounterDataImage=cd.data();sc.range=CUPTI_AutoRange;sc.replayMode=CUPTI_KernelReplay;sc.maxRangesPerPass=16;sc.numNestingLevels=1;sc.minNestingLevel=1;sc.targetNestingLevel=1;if(T(cuptiRangeProfilerSetConfig(&sc)))return 1;
  P(CUpti_RangeProfiler_Start_Params,st);st.pRangeProfilerObject=en.pRangeProfilerObject;T(cuptiRangeProfilerStart(&st));work();P(CUpti_RangeProfiler_Stop_Params,sp);sp.pRangeProfilerObject=en.pRangeProfilerObject;T(cuptiRangeProfilerStop(&sp));
  P(CUpti_RangeProfiler_DecodeData_Params,dc);dc.pRangeProfilerObject=en.pRangeProfilerObject;T(cuptiRangeProfilerDecodeData(&dc));
  P(CUpti_RangeProfiler_GetCounterDataInfo_Params,inf);inf.pCounterDataImage=cd.data();inf.counterDataImageSize=cd.size();T(cuptiRangeProfilerGetCounterDataInfo(&inf));printf("  ranges %zu\n",inf.numTotalRanges);
  for(size_t i=0;i<inf.numTotalRanges;i++){std::vector<double>v(ok.size());P(CUpti_Profiler_Host_EvaluateToGpuValues_Params,ev);ev.pHostObject=h.pHostObject;ev.pCounterDataImage=cd.data();ev.counterDataImageSize=cd.size();ev.rangeIndex=i;ev.ppMetricNames=ok.data();ev.numMetrics=ok.size();ev.pMetricValues=v.data();T(cuptiProfilerHostEvaluateToGpuValues(&ev));for(size_t k=0;k<ok.size();k++)printf("  %zu %s = %g\n",i,ok[k],v[k]);}
 }
}
