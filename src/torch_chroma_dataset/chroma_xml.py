import sys

xml_template = """<?xml version="1.0"?>
<purgaug> 
  <Cfg>
    <cfg_type>{cfg_type}</cfg_type>
    <cfg_file>{cfg_file}</cfg_file>
  </Cfg>

  <MCControl>
    <RNG>
      <Seed>	
        <elem>{seed[0]}</elem>
        <elem>{seed[1]}</elem>
        <elem>{seed[2]}</elem>
        <elem>{seed[3]}</elem>
      </Seed>
    </RNG>

    <StartUpdateNum>{start_idx}</StartUpdateNum>
    <NWarmUpUpdates>{n_therm}</NWarmUpUpdates>  
    <NProductionUpdates>{n_prod}</NProductionUpdates>
    <NUpdatesThisRun>{n_prod}</NUpdatesThisRun>
    <SaveInterval>{n_skip}</SaveInterval>
    <SavePrefix>{save_prefix}</SavePrefix>
    <SaveVolfmt>SINGLEFILE</SaveVolfmt>
  </MCControl>

  <InlineMeasurements>
  </InlineMeasurements>

  <HBItr>
    <GaugeAction>
       <Name>WILSON_GAUGEACT</Name>
       <beta>{beta}</beta>
       <GaugeState>
         <Name>SIMPLE_GAUGE_STATE</Name>
         <GaugeBC>
           <Name>PERIODIC_GAUGEBC</Name>
         </GaugeBC>
       </GaugeState>
    </GaugeAction>
    <HBParams>
      <nOver>3</nOver>
      <NmaxHB>1</NmaxHB>
    </HBParams>
    <nrow>{L} {L} {L} {LT}</nrow>
  </HBItr>

</purgaug>
"""

def write_ini(ini_fname, xml_kwargs):
    if 'cfg_type' not in xml_kwargs:
        xml_kwargs['cfg_type'] = 'WEAK_FIELD'
    if 'cfg_file' not in xml_kwargs:
        xml_kwargs['cfg_file'] = 'dummy'
    if 'start_idx' not in xml_kwargs:
        xml_kwargs['start_idx'] = 0
    xml = xml_template.format(**xml_kwargs)
    with open(ini_fname, 'w') as f:
        f.write(xml)

if __name__ == '__main__':
    xml_kwargs = dict(
        seed=[11, 0, 0, 0],
        start_idx=0, n_therm=100, n_prod=10,
        n_skip=2, save_prefix='/tmp/train_cfg', beta=3.0, L=4, LT=4)
    write_ini(sys.argv[1], xml_kwargs=xml_kwargs)
