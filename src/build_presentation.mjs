/**
 * Rebuild the revised NovaFin board deck from outputs/results.json.
 * Requires Node.js and @oai/artifact-tool. The core analysis has no Node dependency.
 * Usage: node src/build_presentation.mjs [--root PROJECT] [--out FILE] [--render DIR]
 * Never places historical hard-coded performance statistics in the deck.
 */
import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath, pathToFileURL} from 'node:url';
import {createRequire} from 'node:module';
import {parseArgs} from 'node:util';

const args=parseArgs({options:{root:{type:'string'},out:{type:'string'},render:{type:'string'}},strict:true}).values;
const ROOT=path.resolve(args.root ?? path.join(path.dirname(fileURLToPath(import.meta.url)),'..'));
const OUT=path.resolve(args.out ?? path.join(ROOT,'NovaFin_Board_Presentation.pptx'));
const RENDER=args.render ? path.resolve(args.render) : null;
const req=createRequire(import.meta.url);
const artifactModule=process.env.CODEX_PRIMARY_RUNTIME_NODE_MODULES
  ? pathToFileURL(req.resolve('@oai/artifact-tool',{paths:[process.env.CODEX_PRIMARY_RUNTIME_NODE_MODULES]})).href
  : '@oai/artifact-tool';
const {Presentation,PresentationFile}=await import(artifactModule);
const result=JSON.parse(await fs.readFile(path.join(ROOT,'outputs/results.json'),'utf8'));
const m=result.modules;
for(const n of ['1','2','3','4','5','6','7','9','10','11']) {
  if(!m[n]) throw new Error(`Run all analysis modules before creating the presentation. Missing ${n}.`);
}
const C={navy:'#17324D',teal:'#137C8B',gold:'#A77F30',ink:'#273542',muted:'#5C6872',paper:'#F6F8FA',white:'#FFFFFF',line:'#D9E1E7',red:'#A14235'};
const FONT='DejaVu Sans';
const pres=Presentation.create({slideSize:{width:1280,height:720}});
pres.theme.defaultFont=FONT;
pres.theme.colorScheme={name:'NovaFin review',themeColors:{accent1:C.teal,accent2:C.navy,accent3:C.gold,accent4:C.red,accent5:'#6C7F97',accent6:'#537A54',bg1:C.white,bg2:C.paper,tx1:C.ink,tx2:C.muted,dk1:'#000000',dk2:C.navy,lt1:C.white,lt2:C.line,hlink:C.teal,folHlink:'#6C4C85'}};
const evidence=[];
const fmt=(x,n=3)=>x!==null && x!==undefined && Number.isFinite(Number(x))?Number(x).toFixed(n):'Undefined';
const pct=(x,n=1)=>x!==null && x!==undefined && Number.isFinite(Number(x))?`${(Number(x)*100).toFixed(n)}%`:'Undefined';
const integer=x=>x!==null && x!==undefined && Number.isFinite(Number(x))?Number(x).toLocaleString('en-IN'):'Unavailable';
const rupees=x=>`₹${integer(x)}`;
const modelName=x=>String(x??'See model comparison').replaceAll('RandomForest','Random forest').replaceAll('HistGradientBoost','Gradient boosting').replaceAll('Training-mean baseline','Training mean').replaceAll('TrainPrior','Training prior').replaceAll('CalibratedLogistic','Calibrated logistic').replaceAll('BS only','Black–Scholes');
const clean=x=>String(x??'').replaceAll('NO LIVE DEPLOYMENT:','Live trading remains blocked.').replaceAll('₹','₹');
function tx(s,text,x,y,w,h,size=18,opts={}){
 const box=s.shapes.add({name:opts.name??`text-${s.shapes.items.length}`,geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{style:'solid',fill:'none',width:0}});
 box.text=String(text);box.text.style={typeface:FONT,fontSize:`${size}pt`,color:C.ink,insets:0,verticalAlignment:'top',autoFit:'none',wrap:'square',...opts};
 return box;
}
function slide(title,source='outputs/results.json'){
 const s=pres.slides.add();s.background.fill=C.paper;
 tx(s,title,64,43,1150,95,30,{bold:true,color:C.navy,name:'slide-title'});
 tx(s,`NovaFin academic case   ${String(pres.slides.items.length).padStart(2,'0')}`,65,677,1140,23,10,{color:C.muted,name:'footer'});
 evidence.push({slide:pres.slides.items.length,title,source});return s;
}
function note(s,body,source='outputs/results.json'){
 s.speakerNotes.text=`${body}\n\n[Sources]\n${source}\nSource assignment: data/NovaFin Group Capstone Project.docx\n[/Sources]`;
}
function foot(s,t){tx(s,t,65,624,1140,42,11.5,{color:C.muted});}
function para(s,label,body,y,x=65,w=1140){tx(s,label,x,y,w,35,18,{bold:true,color:C.teal});tx(s,body,x,y+42,w,w<600?140:71,18);}
function metric(s,label,value,x,y,w=340,sub=''){
 tx(s,label,x,y,w,35,16,{color:C.muted});tx(s,value,x,y+40,w,65,String(value).length>22?22:(String(value).length>15?26:35),{bold:true,color:C.navy});
 if(sub)tx(s,sub,x,y+113,w,74,15,{color:C.muted});
}
function table(s,headers,rows,{x=65,y=164,w=1140,h=420,widths=null,size=16.5,total=false,vpad=8}={}){
 const vals=[headers,...rows].map(row=>row.map(a=>String(a??'')));
 const t=s.tables.add({rows:vals.length,columns:headers.length,left:x,top:y,width:w,height:h,...(widths?{columnWidths:widths}:{}),values:vals});
 t.cells.block({row:0,column:0,rowCount:vals.length,columnCount:headers.length}).assign({fill:C.white,textStyle:{fontSize:`${size}pt`,typeface:FONT,color:C.ink},margins:{left:10,right:10,top:vpad,bottom:vpad},anchor:'center'});
 t.cells.block({row:0,column:0,rowCount:1,columnCount:headers.length}).assign({fill:C.navy,textStyle:{fontSize:`${size}pt`,typeface:FONT,color:C.white,bold:true}});
 t.borders.assign({style:'solid',fill:C.line,width:1});
 if(total)t.cells.block({row:vals.length-1,column:0,rowCount:1,columnCount:headers.length}).assign({fill:'#E6EFF3',textStyle:{fontSize:`${size}pt`,typeface:FONT,color:C.navy,bold:true}});
 return t;
}
function chart(s,type,categories,series,{x=65,y=170,w=740,h=405,unit='',percent=false,barDirection='column'}={}){
 const chart=s.charts.add(type,{position:{left:x,top:y,width:w,height:h},title:unit,titlePlacement:unit?'aboveChart':'none',titleTextStyle:{typeface:FONT,fontSize:'15pt',color:C.muted},categories,series,hasLegend:series.length>1,legend:{position:'bottom',overlay:false,textStyle:{typeface:FONT,fontSize:'13pt',color:C.ink}},...(type==='bar'?{barOptions:{direction:barDirection,grouping:'clustered',gapWidth:75}}:{lineOptions:{smooth:false}}),xAxis:{textStyle:{typeface:FONT,fontSize:'13pt',color:C.muted},majorGridlines:null,line:{style:'solid',fill:C.line,width:1}},yAxis:{textStyle:{typeface:FONT,fontSize:'13pt',color:C.muted},numberFormatCode:percent?'0.0%':'#,##0.0',majorGridlines:{style:'solid',fill:C.line,width:1}},dataLabels:type==='bar'?{showValue:true,position:'outEnd',numberFormatCode:percent?'0.0%':'#,##0.0',textStyle:{typeface:FONT,fontSize:'14pt',color:C.ink}}:{showValue:false},chartFill:'none',chartLine:{style:'solid',fill:'none',width:0},plotAreaFill:'none'});
 return chart;
}
function decision(n,fallback){return clean(m[n].decision_status??m[n].recommendation??m[n].release_status??fallback);}
function maybeCI(obj,key){const z=obj?.[key];return Array.isArray(z)?`95% bootstrap interval ${fmt(z[0])} to ${fmt(z[1])}`:'';}

// 1 Purpose
{
 const s=pres.slides.add();s.background.fill=C.navy;
 tx(s,'NOVAFIN GROUP',72,68,1136,40,16,{color:'#D8B56B',bold:true});
 tx(s,'Capital allocation review',72,190,1110,115,42,{color:C.white,bold:true});
 tx(s,'Revised machine learning evidence and financial decisions',74,340,1110,90,24,{color:'#DCE7EE'});
 tx(s,'Proposed incremental capital of ₹1,000 crore',74,495,1100,60,24,{color:C.white,bold:true});
 tx(s,'Synthetic academic case   21 November 2026',74,652,1100,30,12,{color:'#DCE7EE'});
 evidence.push({slide:1,title:'Capital allocation review',source:'outputs/results.json'});
 note(s,'The board question is how NovaFin should distribute incremental capital across businesses while controlling risk. This review corrects implementation errors and updates the decision logic. All outcomes come from synthetic teaching data. A code correction can reduce apparent model performance while making the evidence more credible.');
}
// 2 Allocation
{
 const s=slide('Proposed ₹1,000 crore capital envelope');
 const a=m['11'].allocation;const total=a.reduce((v,r)=>v+Number(r.inr_crore),0);if(total!==1000)throw new Error('Capital does not total ₹1,000 crore');
 table(s,['Purpose','₹ crore'],[...a.map(v=>[v.bucket,integer(v.inr_crore)]),['Total',integer(total)]],{x:65,y:157,w:690,h:438,widths:[490,200],size:16,total:true,vpad:6});
 para(s,`Automatic release: ₹${integer(m['11'].automatic_risk_release_crore)} crore`,`₹${integer(m['11'].explicit_equity_hold_crore)} crore for equities remains on hold. Each business must pass its release conditions.`,173,810,395);
 para(s,'Managerial assumptions','The corrected brief uses INR lakh, but synthetic inputs cannot establish comparable marginal risk-adjusted returns or a unique optimal capital allocation.',375,810,395);
 foot(s,'Unreleased budget remains in treasury pending independent validation. The table sets an illustrative planning envelope.');
 note(s,'The allocation sums exactly to 1,000 crore. The precise bucket amounts are managerial scenario assumptions. They are not computed by converting source-unit loan amounts, project investment or liquidity balances to crore. Do not say the model mathematically optimized the capital. Explain each hold/release gate from Module 11.', 'outputs/results.json modules.11; outputs/m11_board_allocation.csv');
}
// 3 Review improvements
{
 const s=slide('Changes that improve the evidence');
 para(s,'Financial accounting','Portfolio values now track drifting holdings, transaction costs and the initial investment consistently.',163);
 para(s,'Model comparisons','Simple baselines remain eligible to win. Model choice and policy thresholds use development data.',295);
 para(s,'Decision transparency','Historical scorecards carry prediction provenance. Weak evidence triggers review or a controlled experiment.',427);
 foot(s,'The original test outcomes had already been inspected. The revised study needs a new prospective sample before deployment.');
 note(s,'Describe three material corrections. The earlier portfolio engine effectively rebalanced daily at fixed weights but charged only at five-day rebalances. Training and holdout score provenance was not distinguished in all exports. Baselines and financial constraints were not consistently integrated with selection. The revised reports now derive claims from current outputs, avoiding hard-coded stale metrics.');
}
// 4 Data coverage
{
 const s=slide('Data coverage and unresolved definitions');
 const labels={strategic_initiatives:'Strategic initiatives',nova_loans:'Loans',nova_transactions:'Transactions',nova_customers:'Customers',nova_market_data:'Daily equity records',nova_liquidity:'Liquidity dates',nova_hft_orderbook:'Order book events',nova_options:'Option records'};
 const rows=Object.entries(result.data_quality).filter(([k])=>labels[k]).map(([k,v])=>[labels[k],integer(v.rows)]);
 table(s,['Dataset','Records'],rows,{x:65,y:165,w:660,h:431,widths:[460,200],size:17});
 para(s,'Point in time data','Option quote dates and default/churn observation horizons remain unspecified.',180,790,420);
 para(s,'Integration scope','Customer identifiers do not link the customer analytics file to loan or transaction records.',379,790,420);
 foot(s,'Module 7 is a supplementary liquidity analysis. The supplied assignment defines no Module 8 task.');
 note(s,'The package contains eight synthetic datasets. Data quality includes semantic checks, beyond null and exact duplicate counts. Different domains may not share a unit or entity key. The integrated recommendation is a business risk synthesis rather than a joined customer-level dataset.');
}
// 5 Evidence overview
{
 const s=slide('Evidence that controls deployment');
 const rows=[
 ['Initiative success',`AUC ${fmt(m['1'].test.roc_auc)}`,'Manual investment diligence'],
 ['Loan default',`AUC ${fmt(m['2'].test.roc_auc)}`,'Calibrated loss and underwriting review'],
 ['Fraud detection',`Test cost ${rupees(m['3'].holdout_cost_inr)}`,'Investigate within staffing capacity'],
 ['Customer churn',`AUC ${fmt(m['4'].churn_test.roc_auc)}`,'Randomized retention experiment'],
 ['Equity selection',`Ridge IC ${fmt(m['5'].ml_challenger_test.rank_ic)}`,'Repair market data before live use'],
 ['HFT execution','Minute-level timestamps','No live HFT release'],
 ['Option pricing',modelName(m['10'].selected_model),'Benchmark with risk limits']
 ];
 table(s,['Use case','Historical test evidence','Decision'],rows,{x:65,y:164,w:1140,h:435,widths:[250,360,530],size:15.5});
 foot(s,'Metrics describe distinct tasks and cannot be added together. Out-of-sample financial evidence remains use-case specific.');
 note(s,'The board should interpret every metric relative to its baseline, uncertainty and financial use. A good credit AUC is not a lending approval mandate. A positive event return does not establish an executable trading strategy. Calibration and eligibility rules need independent operational validation.');
}
// 6 Corporate finance
{
 const s=slide('Module 1  Initiative funding requires diligence');
 metric(s,'Selected model',modelName(m['1'].selected_model),65,166,520,'Validation determines model choice.');
 metric(s,'Historical test ROC AUC',fmt(m['1'].test.roc_auc),680,166,500,`Test sample ${integer(m['1'].test.n)} initiatives`);
 para(s,'Financial method','Three-year cash flows, discount-rate assumptions and failure recovery drive scenario NPV.',390);
 para(s,'Funding decision',`${integer(m['1'].by_decision.Reject??0)} rejected, ${integer(m['1'].by_decision.Review??0)} held for review, ${integer(m['1'].by_decision.Fund??0)} automatically funded. Only optimistic scenarios show positive expected NPV.`,507);
 foot(s,'Source project cash-flow units are unspecified. No direct conversion to the ₹ crore allocation is justified.');
 note(s,`Explain the NPV equation: discounted revenues less annual operating costs less the initial investment. Expected NPV combines success and failure scenarios. The validation-selected model is the constant training prior; it has no ranking power. Scenario counts are ${integer(m['1'].sensitivity_counts.positive_adverse)} positive adverse, ${integer(m['1'].sensitivity_counts.positive_base)} positive base and ${integer(m['1'].sensitivity_counts.positive_optimistic)} positive optimistic expected NPVs. Use sensitivity analysis because operating-cost timing, horizon and salvage assumptions materially affect valuations. Review is not funding authority.`, 'outputs/results.json modules.1; outputs/m1_initiative_decisions.csv');
}
// 7 Credit
{
 const s=slide('Module 2  Default probabilities inform expected loss');
 metric(s,'Historical test ROC AUC',fmt(m['2'].test.roc_auc),65,166,340,'Ranking quality; chance AUC is 0.5.');
 metric(s,'Historical test Brier score',fmt(m['2'].test.brier),465,166,340,'Lower is better for probability accuracy.');
 metric(s,'Modeled ECL relative to EAD',pct(m['2'].weighted_ecl_rate),865,166,340,'Loss estimate under disclosed assumptions.');
 para(s,'Financial translation','ECL equals probability of default multiplied by loss given default and exposure at default.',393);
 para(s,'Approval authority','Illustrative thresholds guide underwriting review. Collateral recovery and default horizon require validation.',510);
 foot(s,'Explainability refers to the selected estimator and its stated output scale. Associations do not establish causes.');
 note(s,`Selected model: ${m['2'].selected_model}. ${m['2'].shap_status??''} The credit loss metric is a teaching approximation. Source labels have no documented observation horizon. This is not an IFRS 9 impairment calculation. Financial approval must combine model outputs with policy, borrower eligibility and verified ability to repay.`, 'outputs/results.json modules.2; outputs/m2_loan_decisions.csv');
}
// 8 Fraud
{
 const s=slide('Module 3  Fraud thresholds minimize assumed cost');
 const z=m['3'];
 chart(s,'bar',['Never flag','Flag all','Selected rule'],[{name:'Test cost in ₹ lakh',values:[z.never_flag_cost_inr,z.flag_all_cost_inr,z.holdout_cost_inr].map(v=>v/100000),fill:C.teal}],{x:65,y:165,w:735,h:415,unit:'Historical test cost in ₹ lakh'});
 metric(s,'Savings versus never flag',pct(1-z.holdout_cost_inr/z.never_flag_cost_inr),840,180,370,`Investigations ${integer(z.holdout_alert_count)}`);
 tx(s,`Average precision ${fmt(z.test_at_selected_threshold.average_precision)}\nRecall ${pct(z.test_at_selected_threshold.recall)}\nPrecision ${pct(z.test_at_selected_threshold.precision)}`,840,410,370,150,20,{color:C.navy});
 foot(s,'Assumptions from the assignment: missed fraud costs ₹10,000 and a false-positive investigation costs ₹500.');
 note(s,`Threshold ${fmt(z.threshold_selected_on_validation,5)} was chosen using validation costs. The search includes never-flag and flag-all outcomes. The final rule is evaluated on ${integer(z.test_at_selected_threshold.n)} later transactions, with whole dates kept in one split. It detects ${integer(z.test_at_selected_threshold.confusion.tp)} frauds, misses ${integer(z.test_at_selected_threshold.confusion.fn)}, and creates ${integer(z.test_at_selected_threshold.confusion.fp)} false positives. Every transaction has the same assumed miss/false-alarm cost. Variable fraud losses, capacity and investigation costs may change the policy. Average precision is the sklearn summary; it is not trapezoidal area under the precision-recall curve. Isolation Forest provides a label-free anomaly comparator, with test average precision ${fmt(z.test_anomaly_pr_auc)}.`, 'outputs/results.json modules.3; outputs/m3_holdout_fraud_queue.csv');
}
// 9 Customers
{
 const s=slide('Module 4  Retention ranking remains experimental');
 metric(s,'Churn test ROC AUC',fmt(m['4'].churn_test.roc_auc),65,166,340,`Historical churn prevalence ${pct(m['4'].observed_churn_rate)}`);
 metric(s,'CLV target fit',`R² ${fmt(m['4'].clv_test_r2,4)}`,465,166,340,'The label is supplied synthetic Estimated_CLV.');
 metric(s,'Illustrative contact capacity','1,000',865,166,340,'Retrospective prioritization demonstration.');
 para(s,'CLV-only prioritization','The churn model fails its targeting gate. The contact demonstration therefore ranks estimated customer value only.',393);
 para(s,'Next evidence','A randomized outreach experiment must measure incremental retention and net contribution after contact cost.',510);
 foot(s,'The historical cohort is a closed-book simulation. It does not measure causal campaign uplift or recovered revenue.');
 note(s,'Do not show the top 1,000 records as a validated live CRM list. These are historical labels with no reliable snapshot dates. The scorecard is retrospective and demonstrates allocation under limited capacity. For an operational contact list, establish active-customer eligibility, consent, timing and a randomized control group.', 'outputs/results.json modules.4; outputs/m4_customer_retention_rank.csv');
}
// 10 Equity return
{
 const s=slide('Module 5  Equity forecasts include an execution delay');
 metric(s,'Selected forecast',modelName(m['5'].selected_model),65,166,520,'Compare simple forecasts before adding complexity.');
 metric(s,'Ridge challenger test rank IC',fmt(m['5'].ml_challenger_test.rank_ic),680,166,500,'The selected constant forecast has no ranking IC.');
 para(s,'Execution clock','Use the close at t for the signal, execute at the close of t+1, and hold through t+6. Purge six sessions at split boundaries.',390);
 para(s,'Data quality gate','Inconsistent OHLC ranges and purported market-wide fields require source clarification before live exposure.',507);
 foot(s,'A positive portfolio return alone does not demonstrate stock-selection skill or robustness across market regimes.');
 note(s,`Forecast MAE ${pct(m['5'].test.mae)}. The corrected target allows processing time before the first executable close. Training and validation purge observations whose label windows cross the boundary. The synthetic close-only exercise must not be claimed as broker-quality tradable price evidence. ${m['5'].assumptions?.join(' ')??''}`, 'outputs/results.json modules.5; outputs/m5_market_predictions.csv');
}
// 11 Portfolio
{
 const s=slide('Module 6  Portfolios use consistent holding costs');
 const strategies=Object.entries(m['6'].strategies);
 table(s,['Strategy','Net return','Sharpe','Max drawdown'],strategies.map(([n,z])=>[n,pct(z.total_return),fmt(z.sharpe_rf0,2),pct(z.max_drawdown)]),{x:65,y:170,w:1140,h:Math.min(360,70*(strategies.length+1)),widths:[470,210,200,260],size:16.5});
 const best=strategies.filter(([_,s])=>Number.isFinite(s.sharpe_rf0)).sort((a,b)=>b[1].sharpe_rf0-a[1].sharpe_rf0)[0];
 tx(s,`Highest historical risk-adjusted result: ${best?.[0]??'unavailable'}`,65,500,1140,55,20,{bold:true,color:C.navy});
 tx(s,'Weights drift with prices between rebalances. Turnover includes rebalancing from those actual holdings.',65,563,1140,65,18);
 foot(s,`Net total returns, ${m['6'].test_start} to ${m['6'].test_end}. Costs: ${fmt(m['6'].strategies['Equal weight'].transactions_cost_bps_per_turnover,0)} bps of gross traded notional. Sharpe uses a zero risk-free rate.`);
 note(s,'The earlier engine held weights constant across daily returns, implicitly rebalancing every day without charging for that trading. The corrected engine tracks holdings through each five-session period and computes turnover from drifted weights. Initial deployment cost and drawdown from initial capital count. These are illustrative net simulated returns, not realized investment profits.', 'outputs/results.json modules.6; outputs/m6_rebalance_portfolios.csv');
}
// 12 Liquidity
{
 const s=slide('Supplementary Module 7  A simple forecast wins');
 const z=m['7'];
 // Source-unit errors are rounded to 0.001 in the embedded chart data so Excel
 // can preserve every chart value; the visible labels show one decimal place.
 chart(s,'bar',['Training median','Ridge','Persistence'],[{name:'Next-day test MAE',values:[z.test_by_model['Training median'].mae,z.test_by_model.Ridge.mae,z.test_by_model.Persistence.mae].map(v=>Number(v.toFixed(3))),fill:C.teal}],{x:65,y:165,w:735,h:415,unit:'Next-day MAE in source units; lower is better'});
 metric(s,'Selected forecast',modelName(z.selected_model),840,180,370,'ML adds no demonstrated advantage over the constant baseline.');
 tx(s,'Base stress: outflows +20%, inflows −15%. Coverage is defined only for a positive funding gap.',840,435,370,150,18,{color:C.navy});
 foot(s,'A supplied buffer ratio is not regulatory LCR. Reserve size needs verified cash-flow units and funding access.');
 note(s,`Model test MAE ${fmt(z.test_mae,2)}, persistence MAE ${fmt(z.test_naive_last_gap_mae,2)}. A training mean or median is a more useful null comparison when gaps resemble noise. Explain whichever method wins validation. A surplus does not become a finite coverage ratio through an artificial denominator floor. ${z.assumptions?.join(' ')??''}`, 'outputs/results.json modules.7; outputs/m7_liquidity_holdout.csv');
}
// 13 HFT
{
 const s=slide('HFT research funded; live execution remains gated');
 metric(s,'Three-class test macro F1',fmt(m['9'].test_macro_f1),65,170,520,'Compare on the same feature information.');
 metric(s,'HFT planning envelope','₹10 crore',680,170,500,'₹1 cr research + ₹2 cr conditional pilot + ₹7 cr scale reserve.');
 para(s,'Event-time mismatch','The target describes a 100 ms movement. The supplied event timestamps have minute resolution.',395);
 para(s,'Economic evidence','Spread-and-fee-adjusted event returns are diagnostic proxies. Overlapping labels cannot establish executable profit.',510);
 foot(s,'The threshold search includes a no-trade outcome. Higher prediction accuracy alone cannot resolve execution risk.');
 note(s,`Selected classifier: ${m['9'].selected_model}. Future return and future price columns are excluded from features. Model comparisons must use identical inputs. An event-return proxy may look attractive after a spread deduction, but queue position, fill probability, latency and actual order sequencing remain unobserved. Therefore no live release is justified.`, 'outputs/results.json modules.9; outputs/m9_hft_test_signals.csv');
}
// 14 Derivatives
{
 const s=slide('Module 10  Option pricing retains economic constraints');
 metric(s,'Selected method',modelName(m['10'].selected_model),65,170,520,'The theoretical benchmark remains eligible to win.');
 metric(s,'Selected holdout MAE',fmt(m['10'].test.mae,2),680,170,500,`Quoted-price source units; ${integer(m['10'].test.n)} test options.`);
 para(s,'Pricing assumptions','European options without dividends. Interest rate and volatility inputs use decimal units.',395);
 const h=m['10'].hedge_example;
 para(s,'Delta hedge example',h?`For 100 long ${String(h.type).toLowerCase()} units, the neutralizing trade is ${fmt(h.underlying_trade_to_delta_neutralize_100_long_options,2)} underlying units. Positive means buy.`:'A delta-neutral position offsets option delta with the underlying asset.',510);
 foot(s,'Expiry is not the quote observation date. The available data support a cross-sectional study only.');
 note(s,`Recomputed benchmark versus supplied Black–Scholes price MAE ${fmt(m['10'].provided_bs_recomputed_mae,4)}. The revision handles expiry and zero volatility explicitly and records output units, price bounds and Greek scale. Vega per one percentage-point change differs by a factor of 100 from vega per unit decimal volatility. Hedge quantities assume one underlying unit per option unless a contract multiplier is supplied.`, 'outputs/results.json modules.10; outputs/m10_option_prices_greeks.csv');
}
// 15 Gates
{
 const s=slide('Release conditions by business');
 table(s,['Business','Condition before scale'],[
 ['Corporate and retail lending','Independent PD calibration and underwriting policy approval'],
 ['Digital banking and fraud','Measured loss reduction and investigation capacity'],
 ['Wealth and retention','Randomized incremental retention benefit after costs'],
 ['Equity investment','Verified prices and prospective net benchmark performance'],
 ['Treasury and derivatives','Cash-flow unit reconciliation and approved risk limits'],
 ['HFT trading','Event sequencing, fills and latency validation']
 ],{x:65,y:165,w:1140,h:430,widths:[390,750],size:16.5});
 foot(s,'No model or reserved budget overrides the responsible business owner and independent risk review.');
 note(s,'The capital envelope sets maximum planning budgets. A held bucket remains unspent and available to treasury. Validation must specify observation periods, accountable owners, stop rules and rollback procedures. Do not state that all growth budgets should be deployed immediately.');
}
// 16 Understanding
{
 const s=slide('Interpreting the revised results');
 para(s,'Better implementation can lower a score','Honest costs, delayed execution and stronger baselines often reduce apparent performance.',165);
 para(s,'Probability quality differs from ranking','ROC AUC evaluates ordering. Calibration and Brier score assess whether predicted probabilities are useful for losses.',297);
 para(s,'Finance decisions require separate evidence','Portfolio net return, fraud cost and customer uplift measure distinct outcomes. A strong score on one task cannot validate another.',429);
 foot(s,'Use the revised module guides for formulas, alternatives, uncertainty and questions likely to arise during the viva.');
 note(s,'This slide is useful when an examiner asks why review did not make every metric improve. The goal is valid inference and financial accounting rather than maximizing an optimistic score. Prediction, economic valuation and authority to act are different steps. Baselines, uncertainty and deployment gates prevent overstating results.');
}
// 17 Limitations
{
 const s=slide('Limitations that still affect the decision');
 para(s,'Synthetic and incomplete economic definitions','Default horizons, CLV realization periods and shared monetary scales are not documented.',163);
 para(s,'Data integrity and observation clocks','Market OHLC and macro inconsistencies, minute HFT timestamps and absent option quote dates restrict use.',295);
 para(s,'Previously examined evaluation data','The original holdout informed earlier interpretation. A fresh prospective sample is required to confirm the revised design.',427);
 foot(s,'The project demonstrates financial decision support. It does not establish production readiness or guaranteed investment returns.');
 note(s,'Do not relabel a previously observed test set as a pristine new external test. The revised implementation can be checked against known financial identities and software tests, but future generalization must be measured on a newly collected, time-valid sample. Explain unit and identifier limitations before comparing amounts across businesses.');
}
// 18 Timeline
{
 const s=slide('A proposed 90-day validation programme');
 table(s,['Period','Work','Decision evidence'],[
 ['Days 0 to 30','Reconcile definitions and source clocks','Signed data dictionary and feature eligibility'],
 ['Days 30 to 60','Run monitored pilots and paper portfolios','Loss, alert workload and prospective forecasts'],
 ['Days 60 to 90','Compare outcomes with control groups','Net financial benefit with uncertainty'],
 ['Quarterly','Review drift and capital release','Stop, revise or scale within approved limits']
 ],{x:65,y:170,w:1140,h:375,widths:[200,460,480],size:16.5});
 tx(s,'HFT remains blocked until the event-data and execution prerequisites are satisfied.',65,571,1140,58,20,{bold:true,color:C.navy});
 note(s,'This is a proposed validation timetable, not an executed deployment. Owners should agree cost definitions, baseline policies, minimum evidence, monitoring frequency and escalation before pilots begin. A retention study requires randomized treatment and control allocation.');
}
// 19 Decision
{
 const s=pres.slides.add();s.background.fill=C.navy;
 tx(s,'Board decision',72,70,1120,72,32,{bold:true,color:C.white});
 tx(s,'Approve a conditional capital envelope',72,202,1120,135,40,{bold:true,color:C.white});
 tx(s,'₹1,000 crore remains subject to business-specific validation and release controls.',74,380,1110,110,25,{color:'#DCE7EE'});
 tx(s,`Automatic risk release: ₹${integer(m['11'].automatic_risk_release_crore)} crore. Equity deployment on hold: ₹${integer(m['11'].explicit_equity_hold_crore)} crore.`,74,555,1100,70,24,{color:'#D8B56B'});
 evidence.push({slide:19,title:'Board decision',source:'outputs/results.json modules.11'});
 note(s,'The requested approval concerns a conditional budget framework. It does not certify every ML model, authorize automatic lending decisions or claim live trading profits. The strongest result of the capstone is a decision policy that responds to evidence quality.');
}
// 20 Backup
{
 const s=slide('Technical backup for questions');
 table(s,['Topic','Answer to explain'],[
 ['Data leakage','Only information available at the decision time can be a feature'],
 ['Thresholds','Validation data choose the operating point and include trivial actions'],
 ['ECL','PD × LGD × EAD under explicitly stated horizon and recovery assumptions'],
 ['Portfolios','Delayed execution, drifting holdings, consistent turnover and drawdown'],
 ['Greeks','Delta hedge sign and volatility/rate units are explicit'],
 ['Capital','A managerial risk envelope, without an estimated common return function']
 ],{x:65,y:165,w:1140,h:430,widths:[250,890],size:16.5});
 foot(s,'Run instructions, test results, exact calculations and presentation questions accompany the revised project.');
 note(s,'Refer to src/run_analysis.py and the supporting market/risk modules for implementation. The reproducibility guide documents execution. The individual decision guides explain why each model, metric, threshold and business rule was chosen, what alternatives were considered and which limitations remain.');
}

if(pres.slides.items.length!==20)throw new Error('Expected 20 slides');
await fs.mkdir(path.dirname(OUT),{recursive:true});
await(await PresentationFile.exportPptx(pres)).save(OUT);
if(RENDER){
 await fs.mkdir(RENDER,{recursive:true});
 for(const [i,s] of pres.slides.items.entries()){
  const blob=await pres.export({slide:s,format:'png',scale:1});
  await fs.writeFile(path.join(RENDER,`slide-${String(i+1).padStart(2,'0')}.png`),new Uint8Array(await blob.arrayBuffer()));
 }
 await fs.writeFile(path.join(RENDER,'evidence.json'),JSON.stringify(evidence,null,2));
}
console.log(JSON.stringify({presentation:OUT,slides:20,previewDirectory:RENDER},null,2));
