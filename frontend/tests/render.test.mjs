import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import vm from 'node:vm';
import * as core from '../public/core.js';
// Render functions are evaluated with inert DOM primitives. This verifies the content logic
// against real handoff snapshots and API examples without claiming browser or ML inference testing.
const source=(await readFile(new URL('../public/app.js',import.meta.url),'utf8')).replace(/^import.*\n/,'').replace(/boot\(\);\s*$/,'');
const perf=JSON.parse(await readFile(new URL('../public/data/performance.json',import.meta.url)));
const demo=JSON.parse(await readFile(new URL('../public/data/demo.json',import.meta.url)));
const presence=JSON.parse(await readFile(new URL('../public/data/presence.json',import.meta.url)));
const fixtureRoot=process.env.BIOTRACE_API_EXAMPLES||new URL('./fixtures',import.meta.url).pathname;
const inputs={};const mockDocument={querySelector:s=>inputs[s]||null,querySelectorAll:()=>[],addEventListener(){}};
let requests=[];
const ctx=vm.createContext({...core,e:core.esc,console,document:mockDocument,window:{addEventListener(){}},location:{hash:'#/overview'},localStorage:{getItem:()=>null,setItem(){}},sessionStorage:{getItem:()=>null,setItem(){}},URL,URLSearchParams,AbortController,setTimeout,clearTimeout,fetch:async url=>{requests.push(url);throw Error('unavailable')},fixture: {perf,demo,presence}});
vm.runInContext(source+'\nObject.assign(app,fixture);',ctx);
for(const [name,fn,match] of [['Overview','overview()','Nature speaks'],['Observation','analysis()','New field observation'],['Discovery','discovery()','Recorded unfamiliar candidates'],['Population','population()','Occupancy across survey waves'],['Field plan','planPage()','Field itinerary'],['Species','speciesPage()','Taxonomic catalogue'],['Performance','performance()','97.7%'],['Settings','settings()','Backend connection']])test('snapshot renders '+name,async()=>{const html=await vm.runInContext(fn,ctx);assert.ok(html.includes(match));assert.ok(!html.includes('undefined'));});
test('population presence and validation tabs',async()=>{vm.runInContext("app.popTab='presence'",ctx);let html=await vm.runInContext('population()',ctx);assert.ok(html.includes('Presence probability matrix'));vm.runInContext("app.popTab='validation'",ctx);html=await vm.runInContext('population()',ctx);assert.ok(html.includes('Data quality audit'));assert.ok(html.includes('Validation &amp; ablation'));vm.runInContext("app.popTab='trends'",ctx)});
if(fixtureRoot){
 const map={'/v1/analytics/summary':'analytics_summary','/v1/analytics/species-distribution':'analytics_species_distribution','/v1/analytics/geographic':'analytics_geographic','/v1/clusters':'clusters','/v1/investigations':'investigations','/v1/population/status':'population_status','/v1/population/summary':'population_summary','/v1/population/species-trends':'population_species_trends','/v1/population/presence':'population_presence','/v1/population/validation':'population_validation','/v1/population/diagnostics':'population_diagnostics','/v1/population/data-quality':'population_data_quality','/v1/species':'species'};
 ctx.fetch=async url=>{requests.push(url);const path=new URL(url).pathname;const file=map[path];if(!file)throw Error('Unexpected path '+path);const payload=JSON.parse(await readFile(fixtureRoot+'/'+file+'.json'));return {ok:true,json:async()=>payload}};
 test('live read render with supplied API contract examples',async()=>{vm.runInContext("app.mode='live'; app.ready={ready:true,model_version:'contract-example'}",ctx);for(const [fn,match] of [['overview()','Live observations'],['discovery()','Investigation queue'],['population()','Occupancy across survey waves'],['planPage()','Field itinerary'],['speciesPage()','Taxonomic catalogue']]){const html=await vm.runInContext(fn,ctx);assert.ok(html.includes(match),fn);assert.ok(!html.includes('undefined'),fn)}const o=JSON.parse(await readFile(fixtureRoot+'/observation_known_multimodal.json'));ctx.example=o;const html=vm.runInContext('observationHTML(example)',ctx);assert.ok(html.includes('Observation report'));assert.ok(html.includes('Ranked alternatives'));});
}
