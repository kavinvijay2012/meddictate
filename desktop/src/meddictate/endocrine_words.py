"""Endocrinology vocabulary: drugs, brands, conditions, tests and eponyms."""

# Generic drug names
ENDO_DRUGS = frozenset(
    """
    abaloparatide acarbose albiglutide alendronate alirocumab alogliptin amiloride aminoglutethimide amlodipine
    anastrozole asfotase aspart atenolol atorvastatin avexitide azathioprine batoclimab belzutifan bempedoic
    betamethasone bexagliflozin bromocriptine bumetanide burosumab buserelin cabergoline cabozantinib cagrilintide
    calcitonin calcitriol canagliflozin canakinumab carbimazole carvedilol cemdisiran cerivastatin chlorpropamide
    chlorthalidone cholecalciferol cinacalcet clomiphene colesevelam conivaptan corticorelin cosyntropin
    crinecerfont cyproterone danuglipron dapagliflozin dasiglucagon deflazacort degarelix degludec
    dehydroepiandrosterone demeclocycline denosumab desmopressin detemir dexamethasone diazoxide donislecel
    doxazosin dulaglutide efgartigimod eflapegrastim elagolix elapegademase elobixibat empagliflozin encaleret
    eneboparatide eplerenone ergocalciferol ertugliflozin estradiol etelcalcetide ethinyl etidronate etomidate
    everolimus evolocumab exenatide ezetimibe fenofibrate finasteride finerenone fludrocortisone flutamide
    fosinopril ganirelix gemfibrozil glargine glibenclamide gliclazide glimepiride glipizide glucagon glulisine
    glyburide gonadotropin goserelin hydrochlorothiazide hydrocortisone hydroxychloroquine ibandronate icodec
    icosapent imeglimin inclisiran infliximab insulin ipilimumab irbesartan isophane ketoconazole ketotifen
    lanreotide lapaquistat lenvatinib letrozole leuprolide levocarnitine levoketoconazole levothyroxine
    linagliptin linzagolix liothyronine liraglutide lisinopril lispro lixisenatide lobeglitazone lomitapide
    lonapegsomatropin lorcaserin losartan lutetium macimorelin maridebart mazdutide mecasermin medroxyprogesterone
    metformin methimazole methylprednisolone methyltestosterone metolazone metoprolol metreleptin metyrapone
    mifepristone miglitol mitotane mycophenolate nafarelin naltrexone natalizumab nateglinide nedosiran niacin
    nivolumab norethindrone octreotide olezarsen olmesartan omarigliptin orforglipron orlistat osilodrostat
    oxandrolone oxytocin palopegteriparatide paltusotine pamidronate paricalcitol pasireotide pegloticase
    pegvisomant pembrolizumab phenoxybenzamine phentermine pioglitazone pitavastatin plozasiran pramlintide
    pravastatin prednisolone prednisone progesterone propranolol propylthiouracil raloxifene relacorilant
    relugolix repaglinide resmetirom retatrutide rimonabant risedronate rituximab romosozumab rosiglitazone
    rosuvastatin satralizumab saxagliptin sebelipase selpercatinib semaglutide sermorelin setmelanotide
    sibutramine simvastatin sirolimus sitagliptin somapacitan somatrem somatrogon somatropin sorafenib
    sotagliflozin spironolactone strontium sulfasalazine sunitinib survodutide telmisartan temozolomide
    teneligliptin teplizumab teprotumumab teriparatide tesamorelin testosterone tibolone tirzepatide tocilizumab
    tolazamide tolbutamide tolvaptan topiramate torsemide triamcinolone trilostane triptorelin troglitazone
    ulipristal valsartan vandetanib vasopressin veligrotug vildagliptin voglibose volanesorsen vosoritide
    zoledronate zoledronic
    """.split()
)

# Brand and device names (always written with a capital)
ENDO_BRANDS = frozenset(
    """
    actonel actos adlyxin admelog afrezza aldactone alkindi amaryl androgel apidra arimidex aristada aromasin
    avandia awiqli baqsimi basaglar benicar bildyos boniva bonsity bydureon byetta bynfezia caduet calcimar
    contrave cortef cortrosyn crenessity crysvita cycloset cytomel decadron dexcom diabeta diovan duetact egrifta
    emflaza estrace evenity eversense evista evkeeza eylea farxiga femara fensolvi fiasp firmagon fortamet forteo
    fortesta fosamax genotropin glucophage glucotrol glucovance glumetza glynase glyset glyxambi gvoke hectorol
    humalog humulin imcivree increlex inpefa inspra invokamet invokana inzirqo isturisa janumet januvia jardiance
    jatenzo jentadueto jubbonti juxtapid jynarque kazano kerendia kombiglyze korlym lantidra lantus leqvio lescol
    levemir levoxyl lipitor livalo lopid lovaza lupron lysodren lyumjev macrilen medrol medtronic merilog
    metopirone miacalcin micardis mounjaro myalept mycapssa natesto natpara nesina nexletol nexlizet ngenla
    norditropin novolin novolog nutropin omnipod omnitrope onglyza orilissa oseni osenvelt osphena ozempic
    palsonify praluent prandin pravachol precose premarin prempro prolia provera qsymia qtern rayaldee rayos
    reclast recorlev repatha rezdiffra rezvoglar rocaltrol rybelsus saizen samsca sandostatin saxenda segluromet
    semglee sensipar serostim signifor skytrofa sogroya soliqua somatuline somavert starlix steglatro steglujan
    stoboclo strensiq supprelin symlin synjardy synthroid tapazole tekturna tepezza testim testopel tirosint
    tolinase toujeo tradjenta tresiba tricor trijardy trilipix triptodur trulicity tryngolza tymlos tzield
    unithroid vascepa victoza vivelle vogelxo voxzogo wegovy welchol welireg wyost xenical xgeva xigduo xultophy
    xyosted yorvipath zegalogue zemplar zepbound zetia zituvio zocor zoladex zomacton zometa zypitamag
    """.split()
)

# People that conditions and signs are named after
ENDO_NAMES = frozenset(
    """
    addison albright allgrove bardet bartter basedow bethesda biedl biermer carney charcot chvostek cowden cushing
    dalrymple dequervain dercum ellison fanconi frohlich gitelman gorlin graefe hashimoto hippel hurthle joffroy
    kallmann kearns klinefelter kussmaul langerhans laron leydig liddle lindau maroteaux mauriac mazabraud mccune
    moebius noonan paget pemberton pendred plummer prader quervain rathke recklinghausen reifenstein riedel
    schwartz sertoli sheehan sipple somogyi sotos stellwag swyer trousseau wermer whipple wolfram wolman zollinger
    """.split()
)

# Conditions, findings, tests and procedures
ENDO_TERMS = frozenset(
    """
    acanthosis acetoacetate achlorhydria acidophil acidosis acromegaly acropachy adenohypophysis adenoma
    adenomatosis adenomatous adipocyte adipokine adiponectin adipose adiposity adipsic adrenal adrenalectomy
    adrenalitis adrenarche adrenocortical adrenocorticotropic adrenogenital adrenoleukodystrophy adrenomedullary
    agouti agranulocytosis albuminuria aldosterone aldosteronism aldosteronoma alkalosis allodynia amenorrhea
    aminotransferase amyloidosis anaplastic androgen androgenetic androgenic android andropause androstenedione
    anechoic anhidrosis anorchia anosmia anovulation anovulatory anteroposterior antidiuretic antimullerian
    antiresorptive antithyroglobulin antithyroid apocrine apolipoprotein apoplexy arginine aromatase aromatization
    arteriosclerosis asthenia atherogenic atherosclerosis athyreotic autoantibodies autoantibody autoimmune
    autonomous autoregulation azoospermia balanitis basophil betahydroxybutyrate bicarbonate biguanide
    bisphosphonate bisphosphonates bitemporal brachydactyly calciphylaxis calcitropic calciuria callosity
    candidiasis carcinoid carcinoma carotenemia carpopedal catabolic catecholaminergic catecholamines
    cheiroarthropathy chemosis cholestasis chondrocalcinosis choriocarcinoma chorionic chromaffin chromogranin
    chylomicronemia clinoid clitoromegaly colloid comedonecrosis corticosteroid corticosterone corticotroph
    corticotrophs corticotropin cortisol cortisone craniopharyngioma cryptorchid cryptorchidism cushingoid
    cytokeratin dehydrogenase deiodinase deiodination demineralization densitometry deoxycorticosterone
    deoxypyridinoline dermatopathy dermopathy desiccated diabetes diabeticorum diabetologist diabulimia
    dihydrotestosterone dihydroxyvitamin dopaminergic dysbetalipoproteinemia dysgenesis dysglycemia
    dyshormonogenesis dyslipidemia dysthyroid enchondromatosis endemic endocrine endocrinologist endocrinology
    endocrinopathy enterochromaffin epiphyseal epiphysis erythrasma estrogen estrogenic estrone euglycemia
    euglycemic eunuchoid euthyroid euvolemic exenteration exocrine exophthalmos extraadrenal extraocular
    extrathyroidal fasciculata ferritin fibroblast fibrocalcific fibrosa follicular folliculitis fructosamine
    galactorrhea galactosemia gastrinoma gastrinomas gastroparesis ghrelin gigantism globulin glomerulosa
    glomerulosclerosis glucagonlike glucagonoma glucocorticoid glucocorticoids gluconeogenesis glucosuria
    glucotoxicity glutamic glycation glycemia glycemic glycogen glycogenolysis glycogenosis glycohemoglobin
    glycosuria goiter goitrogen goitrous gonadal gonadotroph gonadotropins granulomatous gynecoid gynecomastia
    hemianopia hemithyroidectomy hemochromatosis hepatosteatosis hidradenitis hirsutism histiocytosis homeostasis
    homocysteine homocystinuria hydrocephalus hydroxyapatite hydroxycorticosteroids hydroxylase
    hydroxyprogesterone hydroxyvitamin hyperaldosteronism hyperalgesia hyperandrogenemia hyperandrogenism
    hypercalcemia hypercalcemic hypercalciuria hypercatabolic hypercholesterolemia hyperchylomicronemia
    hypercortisolemia hypercortisolism hyperechoic hyperemesis hyperestrogenism hypergastrinemia hyperglycemia
    hyperglycemic hypergonadotropic hyperinsulinemia hyperinsulinism hyperkalemia hyperketonemia hyperlipidemia
    hyperlipoproteinemia hypermagnesemia hypermetabolic hypernatremia hyperosmolar hyperostosis hyperoxaluria
    hyperparathyroidism hyperphagia hyperphosphatemia hyperpigmentation hyperplasia hyperplastic
    hyperprolactinemia hyperreninemic hyperthyroid hyperthyroidism hyperthyroxinemia hypertrichosis
    hypertriglyceridemia hyperuricemia hypervitaminosis hypoaldosteronism hypoalphalipoproteinemia
    hypobetalipoproteinemia hypocalcemia hypocalciuric hypochondroplasia hypochromic hypocitraturia
    hypocortisolism hypoechoic hypoestrogenism hypoglycemia hypoglycemic hypogonadal hypogonadism hypogonadotropic
    hypoinsulinemia hypokalemia hypolipidemia hypomagnesemia hypomineralization hyponatremia hyponatremic
    hypoparathyroid hypoparathyroidism hypophosphatasia hypophosphatemia hypophysectomy hypophysitis
    hypopigmentation hypopituitarism hypopituitary hypoplasia hypoprolactinemia hyporeninemic hyposmia hypospadias
    hypothalamic hypothalamus hypothyroid hypothyroidism hypothyroxinemia hypotonia hypouricemia hypovolemic
    iatrogenic immunoassay immunoglobulins immunoradiometric incidentaloma incretin infundibulum inhibin insipidus
    insulinoma insulinopenia insulitis interstitial intrasellar intrathyroidal iodination iodine iodothyronine
    iodotyrosine isoechogenic isoechoic isthmus isthmusectomy karyotype ketoacid ketoacidosis ketogenesis
    ketogenic ketone ketonemia ketones ketonuria ketosis kisspeptin kwashiorkor kyphoplasty kyphosis lactotroph
    laryngoscopy leptin leptinemia lipase lipemia lipemic lipid lipoatrophy lipodystrophy lipogenesis
    lipohyalinosis lipohypertrophy lipolysis lipoma lipomatosis lipoprotein lobectomy luteinizing lymphadenopathy
    lymphocytic macroadenoma macroalbuminuria macroglossia macronodular macroprolactin macroprolactinemia
    macrosomia macrovascular maculopathy malabsorption marasmus masculinization mastalgia medullary melanocortin
    melanotropin mellitus menarche menopausal menopause metabolic metanephrines metaphysis metastasis metastatic
    microadenoma microalbuminuria microangiopathy microcalcification microcalcifications microcarcinoma
    microfollicular micronodular micropapillary micropenis microvascular mineralocorticoid mineralocorticoids
    mitogen monofilament monogenic mononeuropathy mucocutaneous multinodular myalgias myopathy myxedema
    myxedematous natriuresis natriuretic necrobiosis nephrocalcinosis nephrogenic nephrolithiasis nephropathy
    nesidioblastosis neuroendocrine neuroglycopenia neuroglycopenic neurohypophysis neuropathic neuropathy
    neurophysin nigricans nodular nonketotic normetanephrine normocalcemic normoglycemia normoglycemic
    normothyroid octreoscan oligomenorrhea oligospermia oncocytic oncocytoma onycholysis ophthalmopathy
    ophthalmoplegia optochiasmatic orbitopathy orchidectomy orchiectomy orchiopexy orchitis orthostasis
    orthostatic osmolality osteitis osteoarthropathy osteoblast osteoblastic osteocalcin osteoclast osteoclastic
    osteodystrophy osteogenesis osteogenic osteoid osteomalacia osteonecrosis osteopenia osteopetrosis osteophyte
    osteoporosis osteoporotic osteoprotegerin osteosarcoma ovarian ovulatory oxyphil pancreatectomy pancreatic
    pancreatitis panhypopituitarism panhypopituitary papillary parafollicular paraganglia paraganglioma parasellar
    parathormone parathyroid parathyroidectomy parathyroids paresthesias peptide perimenopausal periorbital
    periosteal petrosal pheochromocytoma pheochromocytomas phosphatase phosphaturia phosphaturic phytosterolemia
    pilosebaceous pinealoma pituicytoma pituitary plasmapheresis polycystic polydactyly polydipsia polyendocrine
    polyglandular polymenorrhea polyneuropathies polyneuropathy polyphagia polyuria postabsorptive postmenopausal
    postprandial postthyroidectomy prandial preadipocyte prediabetes prediabetic preeclampsia pregnenolone
    premenopausal preproinsulin pretibial procollagen progeria prognathism proinsulin prolactin prolactinoma
    proliferative propeptide proptosis psammoma psammomatous pseudoacromegaly pseudocyst pseudofracture
    pseudogynecomastia pseudohyponatremia pseudohypoparathyroidism pubarche pubertal puberty quadrantanopia
    radioimmunoassay radioiodide radioiodine radioligand radionuclide renin resorption resorptive reticularis
    retinopathy retrosternal rhabdomyolysis rickets salivary sarcopenia scintigraphy sclerostin seborrhea
    secretagogue secretagogues sella sellar semaphorin sestamibi sitosterolemia somatomedin somatostatin
    somatostatinoma somatotroph somatotropin spermatogenesis spongiform steatohepatitis steatosis stereotactic
    steroidogenesis steroidogenic striae struma subacute subclinical substernal subtrochanteric succinate
    sulfonylurea sulfonylureas supraclavicular supraphysiologic suprasellar sympathoadrenal syndactyly telopeptide
    tenosynovitis teratoma testicular tetany tetraiodothyronine thelarche thermogenesis thiazolidinedione
    thyrocyte thyroglobulin thyroglossal thyroid thyroidal thyroidectomy thyroiditis thyroidologist thyromegaly
    thyroperoxidase thyrotoxic thyrotoxicosis thyrotroph thyrotropic thyrotropin thyrotropinoma thyroxine toxic
    trabecular transaminase transcortin transferrin transsphenoidal transthyretin triiodothyronine tryptase
    tuberoinfundibular turcica tyrosinemia ultrasonography undervirilization urate uricosuric vanillylmandelic
    vasoactive venlafaxine vertebroplasty vipoma virilism virilization virilized vitiligo xanthelasma xanthoma
    xanthomatosis xerostomia zona
    """.split()
) - ENDO_DRUGS

ENDO_ALL = ENDO_DRUGS | ENDO_BRANDS | ENDO_NAMES | ENDO_TERMS
