"""Nephrology vocabulary: drugs, brands, conditions, tests, dialysis, transplant and eponyms."""

# Generic drug names
NEPH_DRUGS = frozenset(
    """
    abatacept acetazolamide acetylcysteine acyclovir adefovir alemtuzumab aliskiren allopurinol alogliptin alteplase
    amikacin amiloride amlodipine amphotericin anidulafungin anifrolumab apixaban aprocitentan argatroban atacicept
    atenolol atorvastatin atrasentan avacopan azathioprine azilsartan aztreonam baclofen bardoxolone basiliximab
    baxdrostat belatacept belimumab benazepril bendroflumethiazide bicalutamide bisoprolol bivalirudin bortezomib
    bosentan budesonide bumetanide calcifediol calcitriol canagliflozin candesartan captopril carboplatin
    carfilzomib carvedilol caspofungin cefazolin cefepime cefotaxime ceftazidime ceftriaxone chlorothiazide
    chlorthalidone cholecalciferol cidofovir cilastatin cinacalcet cisplatin clonidine colchicine colistimethate
    colistin conivaptan crovalimab cyclophosphamide cyclosporine cysteamine dabigatran dalteparin dapagliflozin
    daprodustat daptomycin daratumumab darbepoetin deferasirox deferoxamine demeclocycline denosumab desidustat
    desmopressin difelikefalin diltiazem dipyridamole dobutamine dopamine doxazosin doxercalciferol eculizumab
    edoxaban eltrombopag empagliflozin enalapril enalaprilat enarodustat enoxaparin entecavir eplerenone epoetin
    eprosartan ergocalciferol ertapenem ertugliflozin erythropoietin esaxerenone esmolol etelcalcetide ethacrynic
    everolimus evocalcet famciclovir febuxostat felodipine fenoldopam ferumoxytol finerenone fludrocortisone
    fomepizole fondaparinux foscarnet fosinopril fosphenytoin furosemide ganciclovir gemcitabine gentamicin
    guanfacine heparin hydralazine hydrochlorothiazide hydroxocobalamin hydroxychloroquine ibuprofen ifosfamide
    imipenem indapamide indomethacin inotersen iodixanol iohexol iopamidol iothalamate iptacopan irbesartan
    isradipine ketorolac labetalol lanreotide lanthanum leflunomide lesinurad letermovir levocarnitine linagliptin
    lisinopril lithium losartan lumasiran mannitol maralixibat maribavir meropenem mesna metformin methazolamide
    methotrexate methyldopa methylprednisolone metolazone metoprolol micafungin midodrine minoxidil mizoribine
    moexipril mofetil molidustat mycophenolate nadolol naproxen narsoplimab nebivolol nedosiran nesiritide
    nicardipine nifedipine nisoldipine nitrofurantoin nitroprusside norepinephrine obinutuzumab octreotide
    ofatumumab olmesartan oseltamivir oxypurinol pamidronate pantoprazole paricalcitol patiromer patisiran
    pegcetacoplan peginesatide pegloticase penicillamine pentamidine perindopril phenoxybenzamine phentolamine
    plazomicin polymyxin posaconazole prazosin prednisolone prednisone probenecid propranolol protamine quinapril
    ramipril rasburicase ravulizumab reloxaliase rituximab rivaroxaban roxadustat sacubitril satralizumab
    selonsertib semaglutide sevelamer sibeprenlimab sirolimus sitagliptin sotagliflozin sparsentan spironolactone
    sulfadiazine sulfamethoxazole tacrolimus tamsulosin tazobactam telitacicept telmisartan tenapanor tenofovir
    terazosin terlipressin thymoglobulin tinzaparin tiopronin tobramycin tocilizumab tolvaptan torsemide
    trandolapril tranexamic triamterene trimethoprim tromethamine urokinase ustekinumab vadadustat valacyclovir
    valganciclovir valsartan vancomycin vasopressin venglustat verapamil voclosporin volixibat vonafexor
    voriconazole warfarin zibotentan zoledronate zoledronic
    """.split()
)

# Brand and device names (always written with a capital)
NEPH_BRANDS = frozenset(
    """
    accupril accuretic aldactazide aldactone altace aranesp astagraf atacand atgam auryxia avalide avapro azor
    benicar benlysta bkemv bumex bystolic campath capoten cardizem cardura catapres cellcept cleocin clolar coreg
    cozaar cubicin cystagon cystaran cytovene cytoxan demadex diovan diuril dyazide edarbi edecrin elitek envarsus
    epogen exforge fabhalta fabrazyme farxiga feraheme ferrlecit filspari fosrenol fragmin fresenius galafold gambro
    gazyva hectorol hemocue hyzaar imuran inderal injectafer inpefa inspra invokana jardiance jesduvroq jynarque
    kayexalate kerendia korsuva krystexxa lasix lokelma lopressor lotensin lotrel lovenox lupkynis mavik maxzide
    micardis mircera monoferric myfortic neoral nephrocaps nephrovite nipro nplate nulojix nxstage orencia oxlumo
    parsabiv permcath phoslo plaquenil prevymis prinivil prismaflex prismax procardia procrit procysbi prograf
    prolia rapamune rayaldee renagel renvela retacrit rezurock rituxan rivfloza rocaltrol samsca sandimmune sensipar
    simulect soliris sular tablo tarka tarpeyo tavneos tekturna tenckhoff tenormin terlivaz tesio thiola triferic
    tryvio tzield uloric ultomiris urocit vafseo valcyte valtrex vanrafia velphoro veltassa venofer vistide voyxact
    xarelto xigduo xphozah zaroxolyn zemplar zenapax zestoretic zestril zortress zurampic zyloprim
    """.split()
)

# People that conditions, signs, formulas and structures are named after. Common surnames (Wilson, Gordon) are left out so that
# a similar patient name is never changed into one
NEPH_NAMES = frozenset(
    """
    alport bartter behcet bence bertin birt bosniak bowman brescia churg cimino cockcroft dietl fabry fanconi gerota
    gitelman goldblatt goodpasture hartnup henle henoch kimmelstiel kussmaul liddle lindau masugi michaelis raynaud
    schonlein sjogren takayasu tamm waldenstrom wegener wunderlich zellweger
    """.split()
)

# Conditions, findings, tests, anatomy and procedures
NEPH_TERMS = frozenset(
    """
    acetate acidemia acidemic acidification acidosis acidotic aciduria afferent agenesis albumin albuminuria
    aldosterone aldosteronism alkalemia alkalemic alkalinization alkalosis alkalotic alkaptonuria alloantibodies
    alloantibody allogeneic allograft allografts allosensitization amyloid amyloidosis anasarca anephric aneurysmal
    angioedema angiography angiokeratoma angiomyolipoma angioplasty angiotensin anion antibody anticardiolipin
    anticoagulation antidiuretic antigenuria antihypertensive antinuclear antiphospholipid antiproteinuric
    antithymocyte anuria anuric apheresis apolipoprotein aquaporin aquaporins aquaresis arcuate arteriolar arteriole
    arterioles arteriolosclerosis arteriosclerosis arteriovenous arteritis ascites atheroemboli atheroembolic
    atherosclerosis atubular auscultation autoantibodies autoantibody autoregulation autosomal azotemia azotemic
    bacteremia bacteriuria basolateral bicarbonate bicarbonaturia bilateral biopsied biopsy bladder brachiobasilic
    brachiocephalic brushite buttonhole cadaveric calcific calcineurin calcinosis calciphylaxis calcitriol calcium
    calculi calculus caliceal calices calyceal calyces calyx cannulated cannulation capillaritis capsulitis
    carbonate cardiomyopathy cardiorenal catheter catheterization catheters cellulitis cephalic ceruloplasmin
    chloride chloridorrhea chyluria citrate citraturia clearance coagulopathy collagenofibrotic collecting colloid
    complement continuous convective convoluted corticomedullary countercurrent creatine creatinine crescentic
    crescents cryoglobulin cryoglobulinemia cryoglobulinemic cryoglobulins cryoprecipitate crystalloid crystalloids
    crystalluria cystatin cystectomy cysteine cystic cystine cystinosis cystinuria cystitis cystogenesis cystogram
    cystography cystometry cystoscopy cystourethrogram cytomegalovirus dehydration dense desensitization diabetic
    dialysance dialysate dialysis dialytic dialyzable dialyze dialyzed dialyzer dialyzers diffuse dimorphic dipstick
    distal diuresis diuretic diuretics donor dyselectrolytemia dysequilibrium dyslipidemia dysmorphic dysplasia
    dysplastic dysuria echogenic echogenicity edema edematous effacement efferent electrolyte electrolytes
    electrophoresis emphysematous encapsulating endocapillary endothelial endotheliitis endotheliosis enuresis
    eosinophil eosinophilia eosinophiluria epithelial epoprostenol erythrocyte erythrocyturia erythropoiesis
    erythropoietic esterase eubacterial euvolemia euvolemic extracapillary extracorporeal extraglomerular extrarenal
    extravasation exudative fascia fenestrated fenestrations ferric ferritin ferrous fibrillary fibrin fibrinoid
    fibrocystic fibromuscular fibronectin fibrosis fistula fistulae fistulas fistulogram foamy focal foramen
    fructosuria galactosidase gammopathy glomerular glomeruli glomerulitis glomerulocystic glomerulomegaly
    glomerulonephritides glomerulonephritis glomerulopathy glomerulosclerosis glomerulotubular glomerulus glucosuria
    glycocalyx glycosuria graft granular granulomatosis granulomatous haptoglobin hematochezia hematocrit hematoma
    hematuria hemoconcentration hemodiafiltration hemodialysis hemodialyzed hemodilution hemodynamic hemofilter
    hemofiltration hemoglobin hemoglobinuria hemojuvelin hemolysis hemolytic hemoperfusion hemoptysis hemosiderin
    hemosiderosis heparinized hepatorenal hepcidin hilar hilum histocompatibility homocysteine homocystinuria
    horseshoe hyaline hyalinosis hydration hydrocalyx hydronephrosis hydronephrotic hydrostatic hydrothorax
    hydroureter hydroureteronephrosis hydroxyapatite hydroxyproline hyperaldosteronism hyperammonemia hypercalcemia
    hypercalcemic hypercalciuria hypercellular hypercellularity hyperchloremia hyperchloremic hyperechoic
    hyperfiltration hyperhomocysteinemia hyperkalemia hyperkalemic hypermagnesemia hypernatremia hypernatremic
    hyperosmolality hyperosmolar hyperoxaluria hyperparathyroidism hyperphosphatemia hyperphosphatemic
    hyperphosphaturia hyperplasia hyperreninemia hyperreninemic hypersensitivity hypertension hypertensive
    hypertonic hyperuricemia hyperuricemic hyperuricosuria hypervolemia hypervolemic hypoalbuminemia
    hypoaldosteronism hypocalcemia hypocalcemic hypocalciuria hypochloremia hypochloremic hypocitraturia
    hypocomplementemia hypocomplementemic hypokalemia hypokalemic hypomagnesemia hypomagnesemic hyponatremia
    hyponatremic hypoosmolar hypoperfusion hypophosphatasia hypophosphatemia hypophosphatemic hypoplasia
    hypoproteinemia hyporeninemic hyposthenuria hypotension hypotonic hypouricemia hypovolemia hypovolemic
    idiopathic immunoadsorption immunocompromised immunofixation immunofluorescence immunoglobulin immunoglobulins
    immunosuppressant immunosuppressants immunosuppression immunosuppressive immunotactoid incontinence indinavir
    indole indoxyl infarction infundibulum inotropic insipidus interdialytic interlobar interlobular intermittent
    interstitial interstitium intraabdominal intracapsular intradialytic intraglomerular intraperitoneal intrarenal
    intratubular intravascular inulin ischemia ischemic isohydric isomorphic isosthenuria isosthenuric isotonic
    jejunoileal juxtaglomerular juxtamedullary kaliuresis kaliuretic karyomegalic ketoacidosis ketoanalogue
    ketoanalogues ketonuria kinetics lactate leukocyte leukocyturia leukoencephalopathy lipiduria lipoprotein
    lithotripsy lobulated lupus lymphangiectasia lymphangioleiomyomatosis lymphocele lymphoproliferative lysozyme
    lysozymuria macroalbuminuria macrohematuria macula malakoplakia matrix maturation medulla medullary megacystis
    megaureter melamine membranoproliferative membranous mesangial mesangiocapillary mesangiolysis
    mesangioproliferative mesangium metabolic metanephric metanephros microalbumin microalbuminuria microaneurysm
    microangiopathic microangiopathy microglobulin microhematuria microscopic micturition mineralocorticoid
    monoclonal mucormycosis multicystic myeloma myeloperoxidase myoglobin myoglobinuria myoglobinuric natriuresis
    natriuretic necrosis necrotizing nephelometry nephrectomies nephrectomy nephritic nephritides nephritis
    nephroblastoma nephroblastomatosis nephrocalcinosis nephrogenesis nephrogenic nephrogram nephrolith
    nephrolithiasis nephrolithotomy nephrologist nephrologists nephrology nephromegaly nephron nephronophthisis
    nephrons nephropathic nephropathies nephropathy nephropexy nephroptosis nephrosclerosis nephroscopy nephrosis
    nephrostolithotomy nephrostomy nephrotic nephrotomogram nephrotoxic nephrotoxicity nephrotoxin nephrotoxins
    nephroureterectomy neurogenic nocturia nodular normocytic normokalemia normotensive obstructive oligoanuria
    oligoanuric oligohydramnios oligomeganephronia oliguria oliguric oncocytoma orthostatic osmolal osmolality
    osmolar osmolarity osmole osmoles osmotic osteitis osteodystrophy osteomalacia oxalate oxalosis pampiniform
    papilla papillae papillary parapelvic paraprotein paraproteinemia parathyroid parathyroidectomy parathyroids
    parenchyma parenchymal parietal pauci pelvicaliceal pelvicalyceal pelviectasis percutaneous pericarditis
    periglomerular perinephric perirenal peritoneal peritoneum peritonitis peritubular permeability permselectivity
    phosphate phosphates phosphatonin phosphaturia phosphaturic phospholipase phosphorus phosphorylase plasma
    plasmapheresis pneumaturia podocalyxin podocin podocyte podocytes podocytopathy podocyturia polyangiitis
    polyarteritis polyclonal polycystic polycystin polydipsia polyneuropathy polyoma polyomavirus polyuria polyuric
    postinfectious postobstructive postrenal poststreptococcal posttransplant potassium preeclampsia preemptive
    prerenal presensitized proliferative prostaglandin protein proteinase proteinuria proteinuric proximal pruritus
    pseudoaneurysm pseudohyperkalemia pseudohypoaldosteronism pseudohyponatremia pseudotumor pyelitis pyelogram
    pyelography pyelolithotomy pyelonephritic pyelonephritis pyeloplasty pyonephrosis pyramids pyuria radiocephalic
    radiocontrast reabsorption reabsorptive recirculation reflux renal renin renogram renography renomedullary
    renovascular reperfusion replacement retroperitoneal retroperitoneum rhabdomyolysis sarcoidosis scintigraphy
    scleroderma sclerosing sclerosis secretion sediment seroconversion sestamibi sieving sodium spherocytes staghorn
    stenosis stenting streptococcal struvite subcapsular subendothelial subepithelial sulfate supersaturation
    tamponade telangiectasia thrombectomy thrombocytopenia thrombocytopenic thromboembolism thrombomodulin
    thrombosis thrombotic thyroidization titratable transferrin transplant transplantation transplanted transplants
    transtubular transudate transudative tubular tubule tubules tubulitis tubulocystic tubulointerstitial
    tubulointerstitium tubulopathy tubuloreticular tubulorrhexis tunneled ultrafiltrate ultrafiltration
    ultrasonography urate uremia uremic ureter ureteral ureteric ureterocele ureterolithiasis ureteropelvic
    ureteroscopy ureterostomy ureterovesical urethra urethral uric uricosuria uricosuric urinalysis urinary urinoma
    urobilinogen urodynamics urogenital urography urolith urolithiasis urologic urologist uromodulin uropathy
    urosepsis urothelial urothelium vascular vasculitides vasculitis vasculopathy vasoconstriction vasopressor
    vasopressors venography venous vesicostomy vesicoureteral viremia visceral waxy xanthine xanthinuria
    xanthogranulomatous xenograft
    """.split()
) - NEPH_DRUGS

NEPH_ALL = NEPH_DRUGS | NEPH_BRANDS | NEPH_NAMES | NEPH_TERMS
