"""Medical word lists used by the sound matcher."""

# Drugs in the app's vocabulary
APP_DRUGS = frozenset(
    """
    abaloparatide acetaminophen acetazolamide albuterol alendronate alirocumab allopurinol alteplase amiloride
    amiodarone amlodipine amoxicillin apixaban aspart aspirin atorvastatin azithromycin belatacept benralizumab
    bosentan bromocriptine budesonide bumetanide buprenorphine bupropion cabergoline calcitriol canagliflozin
    carbamazepine carbidopa carvedilol cefazolin ceftriaxone cephalexin chlorthalidone cholecalciferol cinacalcet
    ciprofloxacin clindamycin clopidogrel colchicine cosyntropin cyclobenzaprine cyclophosphamide cyclosporine
    cytomel dapagliflozin darbepoetin degludec denosumab desmopressin detemir dexamethasone diltiazem dofetilide
    donepezil doxycycline dulaglutide duloxetine dupilumab empagliflozin enoxaparin epinephrine eplerenone epoetin
    erenumab ergocalciferol erythropoietin escitalopram esomeprazole estradiol etelcalcetide etomidate everolimus
    evolocumab ezetimibe famotidine farxiga fentanyl finasteride finerenone flecainide fluconazole fludrocortisone
    fluoxetine fluticasone formoterol furosemide gabapentin glargine glimepiride glipizide glulisine glyburide
    heparin humalog hydralazine hydrochlorothiazide hydrocortisone hydromorphone ibuprofen inclisiran indapamide
    insulin invokana ipratropium iptacopan irbesartan ivabradine januvia jardiance ketamine ketorolac labetalol
    lacosamide lamotrigine lanreotide lanthanum lantus levalbuterol levetiracetam levodopa levofloxacin
    levothyroxine lidocaine linagliptin liothyronine liraglutide lisinopril lispro lokelma lorazepam losartan
    macitentan meloxicam memantine mepolizumab meropenem metformin methimazole methotrexate methylprednisolone
    metoclopramide metolazone metoprolol metronidazole mometasone montelukast morphine mounjaro mycophenolate
    naloxone naproxen nifedipine nintedanib nitrofurantoin nitroglycerin norepinephrine novolog octreotide
    olanzapine omalizumab omeprazole ondansetron oxcarbazepine oxycodone ozempic pantoprazole paricalcitol
    patiromer phenytoin pioglitazone piperacillin pirfenidone pramipexole prasugrel pravastatin prednisone
    pregabalin progesterone prolia propranolol propylthiouracil quetiapine ramipril ranolazine rimegepant
    risedronate rituximab rivaroxaban rizatriptan rocuronium roflumilast romosozumab ropinirole rosuvastatin
    rybelsus sacubitril salmeterol saxagliptin semaglutide sertraline sevelamer sildenafil simvastatin sirolimus
    sitagliptin sparsentan spironolactone succinylcholine sumatriptan synthroid tacrolimus tamsulosin tazobactam
    tenecteplase teriparatide testosterone ticagrelor tiotropium tirzepatide tolvaptan topiramate torsemide toujeo
    tramadol trazodone tresiba triamcinolone triamterene trulicity umeclidinium vadadustat valacyclovir valproate
    valsartan vancomycin venlafaxine verapamil victoza vilanterol warfarin wegovy zepbound zolpidem
    """.split()
)

# Written with a capital letter
PROPER_NAMES = frozenset(
    """
    addison alport babinski bethesda cushing cytomel dexcom farxiga freestyle goodpasture hashimoto humalog
    invokana januvia jardiance lachman lantus lokelma mcmurray mounjaro novolog ozempic prolia romberg rybelsus
    synthroid toujeo tresiba trulicity victoza wegovy zepbound
    """.split()
)

# Real drugs not in the app's vocabulary, so none is "corrected" into a similar one
OTHER_DRUGS = frozenset(
    """
    abacavir acarbose acyclovir adalimumab adenosine alfuzosin aliskiren almotriptan alprazolam amantadine
    amikacin aminophylline amitriptyline amphetamine ampicillin anastrozole apremilast aripiprazole armodafinil
    atazanavir atenolol atomoxetine atropine azathioprine azelastine azilsartan aztreonam baclofen baricitinib
    beclomethasone benazepril benzonatate benztropine betamethasone betaxolol bethanechol bicalutamide bisacodyl
    bisoprolol brexpiprazole brivaracetam bupivacaine buspirone calcitonin candesartan capecitabine captopril
    carboplatin cariprazine carisoprodol caspofungin cefaclor cefadroxil cefdinir cefepime cefixime cefotaxime
    cefotetan cefoxitin cefpodoxime cefprozil ceftaroline ceftazidime cefuroxime celecoxib cetirizine chlorambucil
    chloroquine chlorothiazide chlorpheniramine chlorpromazine chlorpropamide cilostazol cimetidine cisatracurium
    cisplatin citalopram clarithromycin clobazam clobetasol clomiphene clomipramine clonazepam clonidine
    clotrimazole clozapine codeine colesevelam colestipol cyproheptadine dabigatran dalbavancin dalteparin
    dantrolene dapsone daptomycin daunorubicin deferasirox desipramine desloratadine desvenlafaxine
    dexmedetomidine dexmethylphenidate dextromethorphan diazepam diclofenac dicyclomine digoxin dihydroergotamine
    diphenhydramine dipyridamole disopyramide disulfiram divalproex dobutamine docetaxel docusate dolutegravir
    dopamine doripenem doxazosin doxepin doxorubicin doxylamine dronedarone droperidol edoxaban efavirenz
    eletriptan emtricitabine enalapril entacapone entecavir ephedrine epirubicin eprosartan ertapenem erythromycin
    esmolol estazolam eszopiclone etanercept ethambutol ethosuximide etodolac etoposide etoricoxib exenatide
    febuxostat felodipine fenofibrate fexofenadine fidaxomicin fingolimod flavoxate fluocinonide fluorouracil
    fluphenazine flurazepam flurbiprofen flutamide fluvastatin fluvoxamine fondaparinux fosfomycin fosinopril
    fosphenytoin frovatriptan galantamine ganciclovir gemcitabine gemfibrozil gentamicin glucagon glycopyrrolate
    golimumab granisetron guaifenesin guanfacine haloperidol hydrocodone hydroxychloroquine hydroxyurea
    hydroxyzine hyoscyamine ibandronate ibutilide icatibant imatinib imipenem imipramine indomethacin infliximab
    interferon irinotecan isavuconazole isoniazid isoproterenol isotretinoin isradipine itraconazole ivermectin
    ketoconazole ketoprofen ketotifen lamivudine lansoprazole latanoprost leflunomide letrozole leucovorin
    leuprolide levocetirizine levomilnacipran linezolid lisdexamfetamine lithium lixisenatide loperamide
    loratadine lovastatin loxapine lurasidone mannitol maraviroc mebendazole meclizine medroxyprogesterone
    mefloquine megestrol melatonin meperidine mercaptopurine mesalamine metaxalone methadone methazolamide
    methocarbamol methyldopa methylergonovine methylphenidate methyltestosterone metolazone micafungin miconazole
    midazolam midodrine milnacipran milrinone minocycline minoxidil mirabegron mirtazapine misoprostol modafinil
    moexipril montelukast moxifloxacin mupirocin nabumetone nadolol nafcillin naltrexone naratriptan natalizumab
    nateglinide nebivolol nefazodone neomycin neostigmine nevirapine niacin nicardipine nicotine nilutamide
    nimodipine nisoldipine nitroprusside nivolumab nizatidine nortriptyline nystatin ocrelizumab ofloxacin
    olmesartan orlistat orphenadrine oseltamivir oxacillin oxaliplatin oxaprozin oxazepam oxybutynin oxymetazoline
    oxymorphone oxytocin paclitaxel paliperidone palonosetron pamidronate pancuronium paroxetine pembrolizumab
    penicillamine penicillin pentamidine pentazocine pentobarbital pentoxifylline perindopril perphenazine
    phenazopyridine phenelzine phenobarbital phentermine phentolamine phenylephrine physostigmine pilocarpine
    pimozide pindolol piroxicam pitavastatin posaconazole pralidoxime praziquantel prazosin prednisolone
    primaquine primidone probenecid procainamide prochlorperazine promethazine propafenone propantheline propofol
    protamine pseudoephedrine pyrazinamide pyridostigmine pyrimethamine quinapril quinidine rabeprazole raloxifene
    raltegravir ranitidine rasagiline remdesivir remifentanil repaglinide ribavirin rifabutin rifampin rifaximin
    riluzole rimantadine risankizumab risperidone ritonavir rivastigmine rolapitant ropivacaine rosiglitazone
    rufinamide sarilumab scopolamine secukinumab selegiline silodosin sofosbuvir solifenacin sorafenib sotalol
    streptomycin sucralfate sufentanil sulfadiazine sulfamethoxazole sulfasalazine sulindac sunitinib suvorexant
    tacrine tadalafil tamoxifen tapentadol tedizolid telmisartan temazepam tenofovir terazosin terbinafine
    terbutaline teriflunomide tetracycline theophylline thioridazine thiothixene tigecycline timolol tinidazole
    tizanidine tobramycin tocilizumab tofacitinib tolazamide tolbutamide tolcapone tolterodine torasemide
    toremifene trandolapril tranexamic trastuzumab travoprost treprostinil triazolam trifluoperazine
    trihexyphenidyl trimethoprim trospium upadacitinib ursodiol ustekinumab valbenazine valganciclovir vardenafil
    varenicline vecuronium vedolizumab vericiguat vinblastine vincristine vinorelbine voriconazole vortioxetine
    zafirlukast zaleplon zidovudine zileuton ziprasidone zolmitriptan zonisamide
    """.split()
)

# Real clinical words not in the app's vocabulary, protected for the same reason
OTHER_TERMS = frozenset(
    """
    abscess acanthocytosis acetylcholine achalasia acidemia acne acoustic acral acrocyanosis acrodermatitis
    actinic adenitis adenocarcinomatous adenomyosis adenopathy adhesions adipose adnexal agammaglobulinemia
    ageusia agnosia agranulocytosis akathisia akinesia albumin aldosteronism alkalemia allodynia alopecia alveolar
    alveolitis amaurosis amblyopia amenorrhea amnesia amylase amyotrophic anasarca anastomosis androgen anemia
    anencephaly angiodysplasia angioedema angiogram angioma angiomyolipoma angiosarcoma angiotensin anhedonia
    anhidrosis anisocoria ankyloglossia ankylosing ankylosis anorexia anosmia antalgic anterior antibody
    anticoagulation antigen antrum aortic aortitis aortography aphonia aplasia aplastic apnea appendectomy
    appendiceal apraxia aqueous arachnodactyly arachnoid areola arterial arteriogram arteriolar arteriosclerosis
    arteritis arthralgia arthritis arthrodesis arthrogram arthrogryposis arthropathy articular asbestosis
    ascariasis ascending aspergillosis aspiration asterixis astigmatism astrocytoma asymptomatic asystole ataxic
    atherosis atonic atopic atresia atrial atrophy atypical auditory auricular autoimmune autonomic
    autosplenectomy avascular axillary axonal azoospermia babesiosis bacterial bacteriuria balanitis bartholinitis
    basilar benign berylliosis biliary bilirubin bilirubinemia bladder blastomycosis blepharitis blepharospasm
    botulism brachial brachytherapy bradykinin bradyphrenia bradypnea bronchial bronchiole bronchiolitis
    bronchogenic bronchomalacia bronchospastic brucellosis buccal bulbar bullous bunion bursitis cachexia
    calcaneal calcaneus calculus callus calprotectin candidiasis capillary capsulitis carcinoid carcinomatosis
    cardiac cardiogenic cardiomyotomy cardiopulmonary carotid carpal cataract catheter caudal cavernous cecal
    celiac cellular cephalic cerebellar cerebellum cerebral cerumen cervical cervicitis chalazion cheilitis
    chemotherapy chlamydia cholangiocarcinoma cholangiogram cholangitis cholecystectomy cholecystostomy
    choledochal choledocholithiasis cholestasis cholesteatoma cholesterol chondroma chondromalacia chondrosarcoma
    chorea chorioamnionitis choriocarcinoma chorionic chorioretinitis choroid chronic chylothorax cirrhotic
    claudication clavicle clonus coagulation coccidioidomycosis coccygeal cochlear colectomy colic colitic colitis
    coloboma colonic colorectal colostomy colposcopy comatose comedones comminuted concussion condyle congenital
    congestion congestive conization conjunctiva constipation contracture contusion convulsion cornea corneal
    coronal coronary cortical corticosteroid coryza costochondral costochondritis cranial craniectomy
    craniopharyngioma craniotomy crepitus croup cryoglobulinemia cryptococcal cryptorchidism cubital cutaneous
    cyst cystadenoma cystic cysticercosis cystinuria cystitis cystocele cystoscopy cytology cytopenia
    dacryocystitis dactylitis debridement decubitus deglutition dehydrogenase delirium deltoid dementia
    demyelinating demyelination dermal dermatographism dermatology dermatomyositis dermatophyte dermatosis
    descending desquamation dextrocardia dextrose dialysis diaphragm diaphragmatic diarrhea diastolic diphtheria
    diplopia discectomy discitis dislocation distal distension diuresis diuretic diverticula diverticular dorsal
    dorsiflexion ductal duodenal duodenitis dural dyschezia dyscrasia dysdiadochokinesia dysesthesia dysgerminoma
    dysgeusia dyskinesia dyslexia dysmenorrhea dysmetria dysmorphic dyspareunia dyspepsia dysphasia dysphonia
    dysphoria dysplasia dyspneic dysrhythmia dystrophy dysuric ecchymoses echocardiography eclampsia ectopic
    ectropion eczema edema edematous effacement ehrlichiosis ejection electrolyte electromyography emaciated
    embolic embolization embolus emesis emphysematous empyema encephalocele endocardial endometrial endometriosis
    endometritis endometrium endotracheal enophthalmos enteral enteritis enterocele enterocolitis enteropathy
    entropion enuresis eosinophilia eosinophilic ependymoma epicardial epidermal epidermoid epididymitis epidural
    epigastric epiglottitis epileptic epiphora epiphyseal epispadias epithelial erosive eructation erysipelas
    erythematous erythroblastosis erythrocyte erythrocytosis erythroderma esophageal esophagectomy esophagram
    esotropia estrogen eustachian euthyroid euvolemic exanthem excoriation exophthalmos exostosis exotropia
    extensor extremity extubation exudate exudative facial fascial febrile fecal femur fibrillary fibrinogen
    fibroadenoma fibroid fibroma fibrosarcoma fibrotic fibrous fibula filariasis fissure flaccid flank flatulence
    flexion flexor fluctuance folliculitis foramen fracture fundoplication fungal furuncle galactorrhea
    gallbladder gallstone ganglion ganglioneuroma gangrene gastrectomy gastric gastrin gastrocnemius
    gastroesophageal gastrointestinal gastroparesis gastroschisis gastrostomy genital giardiasis gingival
    gingivitis glaucoma glioblastoma glioma globulin globus glossitis glucagonoma glucose gluteal glycosuria
    gonadotropin gonorrhea gout granulation granulocyte granuloma gynecology halitosis hallux hamartoma hamstring
    heartburn hemangioma hemarthrosis hematocrit hematology hematopoietic hemianopsia hemiballismus
    hemochromatosis hemoglobin hemoglobinopathy hemoglobinuria hemolysis hemopericardium hemoperitoneum hemophilia
    hemorrhagic hemorrhoid hemorrhoids hemostasis hemothorax hepatic hepatoblastoma hepatocellular hepatology
    hepatoma hepatorenal hepatosplenomegaly hernia herpes herpetic hiatal hidradenitis hilar hirsutism
    histiocytosis histology histoplasmosis hives hoarseness homocysteine homocystinuria humerus hydatidiform
    hydrocele hydrocephalus hydrosalpinx hygroma hyperactive hyperacusis hyperalgesia hyperammonemia
    hyperbilirubinemia hypercalciuria hypercarbia hypercoagulable hypercortisolism hyperemesis hyperemia hyperemic
    hyperesthesia hyperhidrosis hyperkeratosis hyperkinetic hyperlipoproteinemia hypermagnesemia hyperopia
    hyperoxaluria hyperoxia hyperpigmentation hyperplasia hyperpnea hyperthermia hypertonia hypertonic
    hypertrichosis hypertrophic hyperuricemia hyperventilation hyperviscosity hypervolemia hypoactive
    hypoalbuminemia hypochondriasis hypocortisolism hypoechoic hypofibrinogenemia hypogammaglobulinemia
    hypogastric hypoglossal hypokinesis hypoperfusion hypophosphatemia hypoplasia hypopnea hypoproteinemia
    hypospadias hypothermia hypotonia hypotonic hypovolemia hypoxia hypoxic hysterectomy iatrogenic ichthyosis
    icterus idiopathic ileal ileitis ileostomy iliac immunoglobulin immunosuppression impetigo incontinence
    indigestion indurated induration infarct infection infectious inferior inflammation inflammatory infrarenal
    inguinal insomnia insulinoma intercostal intermittent intestinal intraabdominal intraarticular intradermal
    intramuscular intraocular intraparenchymal intrathecal intravascular intravenous intraventricular
    intussusception iridocyclitis iritis irritable ischemic ischial jejunal jugular keloid keratitis
    keratoacanthoma keratoconus keratomalacia keratosis ketones ketonuria kyphosis labial labyrinthitis lacrimal
    lactation lactic lacunar lamina laminectomy laparoscopy laparotomy laryngeal laryngitis lateral latissimus
    legionellosis leiomyoma leishmaniasis leptospirosis lethargy leukemia leukocyte leukocytes leukocytoclastic
    leukoencephalopathy leukopenia leukoplakia levator lichen lichenification lipase lipodystrophy lipoma
    lithotripsy livedo lobar lobectomy lobular lordosis lumbar lumbosacral lumpectomy lupus lymphadenitis
    lymphangioma lymphangitis lymphatic lymphedema lymphocyte lymphocytic lymphocytosis lymphogranuloma lymphoid
    lymphoma lymphopenia macrocytic macrocytosis macular malabsorption malaise malar malignant malleolus malunion
    mammary mammogram mandible mandibular mastalgia mastectomy mastitis mastocytosis mastoid mastoiditis maxilla
    maxillary medial mediastinal mediastinum medulloblastoma megacolon megaloblastic melanoma melena menarche
    meningeal meningioma meningocele meningoencephalitis menopause menorrhagia menses mesenteric metabolic
    metacarpal metaplasia metastases metastatic metatarsal methemoglobinemia metrorrhagia microcytic micturition
    miliary miosis mitral mononeuropathy mononucleosis morphology mucormycosis mucosa mucosal mucous multifocal
    multigravida myasthenia mycosis mydriasis myelitis myelodysplastic myelofibrosis myeloma myelomeningocele
    myocardium myoclonus myoglobin myoglobinuria myoma myomectomy myopathy myopia myopic myositis myotonic
    myringotomy myxoma nasopharyngeal nausea necrotic neonatal neoplasia neoplasm nephrectomy nephritis
    nephroblastoma nephrocalcinosis nephrology nephroptosis nephrosis nephrostomy nephrotoxic neuralgia neuritis
    neuroblastoma neurofibromatosis neurogenic neurologic neurology neuroma neuropathic neurosis neurosyphilis
    neutrophil neutrophilia nevus nocturnal nodular nodule nulliparous nummular obstipation obstructive obtunded
    occipital occlusion occult ocular odynophagia oligoarthritis oligohydramnios oligomenorrhea omphalocele
    onychomycosis oophorectomy ophthalmoplegia optic oral orbital orchiectomy orchitis oropharynx orthostatic
    orthotopic osteoblastic osteochondroma osteogenesis osteolytic osteomalacia osteonecrosis osteopetrosis
    osteoporotic osteosarcoma osteotomy otalgia otorrhea otosclerosis ototoxicity ovarian ovulation palatal palmar
    palpable palpation pancolitis pancreatectomy pancreatic panhypopituitarism papilledema papilloma papular
    papule paracentesis paraganglioma parakeratosis paralysis paraneoplastic paraphimosis paraplegia
    paraproteinemia paraspinal parasternal parathyroidectomy parietal paronychia parotid parotitis paroxysmal
    parturition patella patellar patent pathologic pectoral pediatric pelvic pelvis pemphigoid pemphigus peptic
    percutaneous perforation perianal pericardial pericardium perineal periodontal periodontitis periorbital
    periosteal peripheral peristalsis peritonsillar perivascular pertussis petechiae petechial phalanges phalanx
    pharyngeal pharynx phimosis phlebitis phlebotomy phlegm phlegmon phosphatase phrenic pilonidal pinealoma
    pityriasis placenta placental plantar plasma platelet pleura pleural pleurisy pleuritic pleurodesis
    pleurodynia pneumatosis pneumococcal pneumoconiosis pneumocystis pneumomediastinum pneumonectomy pneumonitis
    pneumoperitoneum poikiloderma polyarteritis polyarthritis polycythemia polydipsia polyhydramnios polymyalgia
    polymyositis polyneuropathy polyp polypectomy polyphagia polyps popliteal porphyria portal posterior postictal
    postoperative postprandial posttraumatic prealbumin preeclampsia preoperative presbyopia presyncope priapism
    procalcitonin proctalgia proctitis prodrome prolapse proliferative pronation prone prophylaxis proptosis
    prostaglandin prostate prostatectomy prostatism prosthesis prosthetic proximal pruritic pseudogout
    pseudohypoparathyroidism pseudotumor psittacosis psoriatic psychosis psychotic pterygium ptosis pubic
    puerperal pulmonic pulseless pupil purpura purulent pustular pustule pyelogram pyloric pyloromyotomy pyoderma
    pyogenic pyosalpinx pyuria quadriceps quadriplegia radial radiation radicular radiculitis radiography
    radiology radius rales rebound rectal rectocele rectum reflux refractory renal retention reticulocyte retinal
    retinitis retinoblastoma retrocardiac retrograde retroperitoneal retrosternal reversible rhabdomyosarcoma
    rheumatic rheumatoid rheumatology rhinitis rhinosinusitis rigors rosacea rotator rubella rupture saccular
    sacral sacroiliac sacroiliitis saline salivary salpingectomy salpingitis saphenous sarcoma sarcopenia scabies
    scapula scapular schistosomiasis schwannoma sciatic sciatica sclera scleral scleritis scleroderma sclerosing
    scoliosis scotoma scrotal scrotum sebaceous seborrheic secretion sedation seminoma sensorimotor sensorineural
    septal septicemia septum seroma serosanguineous serous shoulder sialadenitis sialolithiasis sigmoid
    sigmoidoscopy silicosis sinus sinusoidal soleus somatostatinoma somatotropin somnolence somnolent spasm
    spasmodic spastic spasticity spherocytosis sphincter spinal splenectomy splenic spondylitis
    spondyloarthropathy sputum squamous stapes steatohepatitis steatorrhea sternal sternotomy sternum steroid
    stomatitis strabismus stratification strep streptococcal striated strongyloidiasis stupor stye subarachnoid
    subclavian subclinical subdural sublingual subluxation submandibular submental substernal suicidal superficial
    superior supination supine suppurative supraclavicular suprapubic supraventricular suture symphysis
    symptomatic syncopal syndesmosis synovial synovitis syphilis syringomyelia systemic systolic tachyarrhythmia
    tamponading tarsal telangiectasia temporal tendinosis tendon tendonitis tenesmus tenosynovitis teratoma
    testicular tetanus tetany tetralogy tetraplegia thalassemia thecal thenar thoracentesis thoracic thoracolumbar
    thoracotomy thready thrill thrombectomy thromboangiitis thrombocythemia thrombocytosis thromboembolic
    thromboembolism thrombolysis thrombophilia thrombophlebitis thrombus thymoma thymus thyroidectomy thyrotomy
    thyrotoxic thyrotropin tibia tibialis tinea tonsillar tonsillectomy tonsils torsion torticollis toxemia
    toxocariasis toxoplasmosis trachea tracheal tracheitis tracheomalacia tracheostomy tracheotomy transaminase
    transaminitis transesophageal transfusion transient transthoracic transverse trapezius trauma traumatic tremor
    tremulous trichomoniasis trichotillomania tricuspid trigeminal triglyceride triglycerides trochanter
    trochanteric tuberculosis tuberosity tularemia tumor turbinate tympanic tympanostomy ulcer ulceration ulna
    ulnar umbilical unilateral ureteral ureterolithiasis ureteroscopy urethral urethritis urinalysis urinary urine
    urodynamic urology uropathy urosepsis urothelial urticarial uterine uveitis uveoparotitis uvula uvulitis vagal
    vaginal vaginitis vaginosis valgus valvular valvuloplasty varicella varices varicocele varicose varus vascular
    vascularized vasculopathy vasectomy vasoconstriction vasodilation vasopressin vasospasm vasovagal venous
    ventilation ventilator ventral ventriculomegaly ventriculoperitoneal verruca vertebra vertebral vesical
    vesicle vesicular vestibular vestibulitis vipoma viscera visceral viscous vitiligo vitreous vocal volar
    volvulus vomiting vulvar vulvovaginitis wheezes xanthelasma xanthoma xerosis xerostomia zoster
    """.split()
)
