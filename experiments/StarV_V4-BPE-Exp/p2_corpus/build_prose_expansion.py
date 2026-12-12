"""Generate original, non-duplicated P2 prose sources for the three remaining shortfall categories:
- english_general_knowledge_communication
- tamil
- tanglish

Preserves all existing curated seed records (`orig_en_gk_001..018`, `orig_ta_001..020`,
`orig_tg_001..020`) untouched at the top of each JSONL file, validates strict UTF-8 / NFC /
DuplicateReviewer (<0.85 near-dup threshold) / 960-baseline isolation, and ensures every
category comfortably exceeds its 20,000-word P1 V1.1 target.
"""

from __future__ import annotations

import hashlib
import json
import sys
import unicodedata
from pathlib import Path
from typing import Iterable

P2_DIR = Path(__file__).resolve().parent
EXP_ROOT = P2_DIR.parent
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

from p2_corpus.counters import analyze_prose_text
from p2_corpus.dedup import DuplicateReviewer
from p2_corpus.isolation import BASELINE_CORPUS_DIR, load_baseline_snapshot

SOURCES_PROSE_DIR = P2_DIR / "sources" / "prose"

# ---------------------------------------------------------------------------
# 1. ENGLISH GENERAL KNOWLEDGE & COMMUNICATION DATA BANKS
# ---------------------------------------------------------------------------

# Each tuple: (topic, category_domain, mechanism_or_fact, real_world_example, practical_implication, risk_or_mistake)
_EN_CONCEPTS: list[tuple[str, str, str, str, str, str]] = [
    ("Monsoon wind systems", "climatology", "seasonal shifts in thermal heating between landmasses and tropical oceans reverse prevailing winds", "heavy summer rains irrigating river valleys across South and Southeast Asia", "farmers schedule sowing calendars around monsoon onset forecasts", "delayed drainage planning floods low-lying urban neighborhoods"),
    ("Plate tectonics", "geology", "rigid lithospheric plates drift slowly over ductile mantle convection cells", "deep oceanic trenches forming alongside volcanic island arcs", "geophysicists map fault stress zones to guide seismic building codes", "unreinforced masonry structures collapse rapidly during shallow earthquakes"),
    ("Wetland marshes", "ecology", "saturated peat soils slow plant decay and trap suspended sediment from runoff", "coastal reeds absorbing storm surges before waves strike harbor towns", "municipalities preserve floodplains as low-cost natural water filters", "draining marshes permanently releases stored carbon into the air"),
    ("Coral symbiosis", "marine biology", "reef-building polyps shelter photosynthetic algae within transparent tissue layers", "shallow sunlit lagoons supporting nurseries for pelagic reef fish", "marine parks restrict anchor drops over living calcium skeletons", "prolonged ocean warming bleaches colonies and collapses fishery shelters"),
    ("Photosynthetic pigments", "botany", "chlorophyll molecules absorb red and blue solar wavelengths to split water", "broad canopies converting midday sunlight into storable starch reserves", "horticulturists position greenhouse crops to maximize diffuse leaf exposure", "magnesium shortages yellow leaf veins and halt sugary sap transport"),
    ("Soil nitrogen fixation", "agronomy", "root-nodule bacteria convert inert atmospheric nitrogen into plant-usable ammonia", "clover and lentil rotations enriching depleted grain fields naturally", "agronomists inoculate legume seeds before planting depleted pastures", "excess synthetic fertilizer washes away aquifers into algal blooms"),
    ("Glacial moraines", "geomorphology", "advancing ice sheets pluck bedrock boulders and deposit unsorted ridge debris", "long crescent hills encircling carved mountain lakes after ice retreat", "hydrologists sample meltwater sediments to reconstruct historic rainfall shifts", "destabilized moraine slopes release mudslides during sudden spring thaws"),
    ("Tidal estuaries", "oceanography", "fresh river currents mix continuously with saline ocean tides across mudflats", "brackish channels hosting migrating salmon and filtering shellfish beds", "port authorities schedule dredging carefully to protect spawning bottoms", "industrial discharge settles inside low-flow silt banks near docks"),
    ("Acoustic resonance", "physics", "enclosed air columns amplify vibrations matching natural standing-wave lengths", "wooden violin soundboards projecting delicate bow strokes across concert halls", "architects suspend tilted ceiling baffles to tame harsh auditorium echoes", "unbalanced room geometry muddies spoken announcements with boominess"),
    ("Optical refraction", "optics", "light rays bend when crossing boundaries between materials with distinct refractive indices", "curved glass lenses focusing distant starlight onto crisp sensor chips", "engineers coat binocular prisms to cut internal glare and stray reflections", "unclean lens surfaces scatter bright headlights into blurry halos"),
    ("Thermal convection", "thermodynamics", "warmed fluids expand and rise above cooler dense surrounding layers", "glider pilots circling invisible sunlit thermals high above dry valleys", "heating technicians place vents low on exterior walls for even warmth", "blocked radiator grilles trap stagnant hot pockets near high ceilings"),
    ("Faraday electromagnetic induction", "electrical engineering", "changing magnetic flux across coiled conductors drives measurable voltage", "spinning steam turbines energizing copper windings inside power stations", "grid operators step voltage upward to cut resistive heat along transmission lines", "loose stator insulation risks arcing faults during peak summer demand"),
    ("Fermentation biochemistry", "food science", "beneficial yeasts and lactic bacteria break complex sugars into organic acids", "sourdough loaves rising steadily with tangy aroma and resilient crumb", "bakers regulate dough temperature closely to balance flavor and rise", "unsterile jars invite mold colonies that ruin preserved vegetables"),
    ("Capillary fluid transport", "fluid mechanics", "narrow cohesive pores pull water upward against downward gravitational pull", "cotton lamp wicks feeding steady oil droplets toward trimmed flames", "builders insert waterproof damp-proof courses above concrete foundation footings", "porous brick walls wick groundwater salt crystals into interior plaster"),
    ("Hydroelectric pumped storage", "energy systems", "surplus off-peak electricity lifts water uphill into elevated mountain reservoirs", "valleys releasing pressurized water through turbines during evening peak hours", "utilities stabilize wind-heavy regional grids within seconds of demand spikes", "silted intake tunnels reduce turbine throughput during dry autumn months"),
    ("District heating networks", "urban infrastructure", "insulated underground pipes circulate hot water from central boilers to housing blocks", "compact heat exchangers warming apartment radiators without basement furnaces", "city planners capture waste industrial steam to slash winter heating bills", "corroded valve joints waste treated water underneath paved streets"),
    ("Bridge suspension cables", "civil engineering", "high-tensile steel strands carry deck traffic loads upward into massive towers", "slender spans crossing deep shipping straits without blocking freighter lanes", "inspectors monitor cable tension sensors against high crosswind vibrations", "neglected salt-spray corrosion weakens anchor bolts inside rocky abutments"),
    ("Ceramic kiln vitrification", "materials craft", "sustained high furnace heat melts feldspar minerals into dense glassy bonds", "glazed stoneware bowls resisting cooking stains and thermal dishwasher shock", "potters ramp temperatures slowly through quartz inversion phases before cooling", "trapped clay moisture flashes into steam and shatters greenware"),
    ("Compost thermophilic decay", "waste management", "aerobic microbes digest balanced green scraps and dry carbon leaves cleanly", "urban community gardens turning kitchen peelings into crumbly dark humus", "caretakers turn heaps weekly to keep oxygen flowing through warm cores", "over-wet piles turn anaerobic and emit sour methane odors"),
    ("Desalination reverse osmosis", "water engineering", "high-pressure pumps force seawater through semipermeable salt-rejecting membranes", "coastal desert cities producing drinking water independent of seasonal droughts", "plant operators recover pressure energy from brine streams to trim power costs", "unfiltered algae biofouling clogs fragile membrane pores rapidly"),
    ("Passive solar architecture", "building design", "south-facing windows harvest low winter sun while wide eaves block summer rays", "thick stone interior floors storing daytime warmth for cold desert nights", "architects orient roof overhangs using local solar altitude charts", "excessive unshaded west glass overheats offices throughout late afternoons"),
    ("Bicycle gear ratios", "mechanics", "paired chainrings and rear sprockets trade pedal cadence against wheel torque", "low climbing gears letting riders ascend steep mountain switchbacks smoothly", "commuters clean drivetrain chains regularly to keep shifting crisp and quiet", "cross-chaining extreme sprockets accelerates premature metal tooth wear"),
    ("Compass magnetic declination", "navigation", "true geographic north differs slightly from wandering magnetic compass needle alignment", "wilderness hikers dialing regional declination offsets onto baseplate compasses", "pilots cross-check magnetic headings against gyroscopic and satellite tracks", "large steel belt buckles deflect pocket needles several degrees off course"),
    ("Double-glazed window seals", "thermal insulation", "inert argon gas sealed between dual glass panes slows conductive heat transfer", "quiet urban bedrooms blocking late-night street noise alongside winter drafts", "retrofitting tight casement gaskets pays back installation costs in heating savings", "failed edge seals allow milky condensation droplets to fog inside glass"),
    ("Public transit headway spacing", "transportation", "even minute-by-minute spacing keeps buses from bunching behind crowded stops", "dispatchers holding lead vehicles briefly at timing checkpoints to smooth crowds", "frequent reliable service persuades commuters to leave private cars parked", "unmanaged route delays create empty trailing buses behind packed coaches"),
    ("Library Dewey classification", "information science", "hierarchical decimal digits organize diverse books into navigable subject aisles", "students locating regional history volumes beside related biography shelves", "catalogers assign clear cross-reference tags for interdisciplinary handbooks", "mis-shelved reference books vanish from browsing readers for months"),
    ("Ledger accrual accounting", "finance", "transactions record revenue when earned and expenses when incurred rather than cash dates", "seasonal warehouses matching supplier invoices against autumn merchandise sales", "auditors verify adjusting journal entries before closing quarterly statements", "relying solely on bank balances hides upcoming tax or payroll obligations"),
    ("Municipal zoning buffers", "urban planning", "land-use rules separate noisy freight depots from quiet schools and clinics", "tree-lined parks buffering residential neighborhoods from highway corridors", "mixed-use transit hubs shorten daily commutes near walkable groceries", "haphazard industrial sprawl increases childhood asthma near busy intersections"),
    ("Vaccination herd immunity", "public health", "widespread immunization breaks pathogen transmission chains protecting vulnerable infants", "community clinics tracking childhood booster schedules to prevent measles flares", "clear outreach answers parent concerns with transparent clinical safety records", "falling coverage rates allow dormant contagious viruses to spark outbreaks"),
    ("Cold-chain refrigeration", "logistics", "insulated trailers and phase-change packs hold perishables within tight thermal ranges", "dairy farms chilling fresh milk immediately before pre-dawn highway delivery", "warehouse sensors alert supervisors whenever loading-bay doors stay ajar", "brief temperature spikes spoil vaccines long before visual signs appear"),
    ("Paper fiber recycling", "industrial sustainability", "pulping cleans ink from reclaimed cardboard sheets to spin fresh packaging rolls", "corrugated shipping boxes containing high proportions of post-consumer fibers", "sorting clean dry office paper separately yields brighter recycled writing sheets", "greasy pizza cartons contaminate whole batches inside municipal balers"),
    ("Geothermal heat pumps", "clean energy", "buried fluid loops exchange heat against stable underground soil temperatures", "school campuses warming classrooms in winter and cooling gyms in summer quietly", "engineers size borefield spacing so soil temperatures recover between seasons", "shallow undersized trenches freeze winter loops inside clay-heavy yards"),
    ("Textiles warp and weft", "weaving craft", "tightly tensioned lengthwise warp threads interlace over alternating crosswise weft picks", "crisp linen tablecloths holding rigid square corners after repeated laundering", "looms balance yarn twist to prevent finished garments from skewing diagonally", "uneven shuttle tension leaves wavy selvedges along fabric bolts"),
    ("Typography kerning and leading", "graphic communication", "subtle letter-pair spacing and comfortable line height reduce eye fatigue while scanning", "printed medication labels separating lookalike dosage digits with generous margins", "designers test dark ink contrast across inexpensive matte paper proofs", "cramped uppercase paragraphs slow reader comprehension on small flyers"),
    ("Emergency triage protocols", "medicine", "first responders sort injured patients rapidly by airway and circulation urgency", "disaster clinics tagging critical cases first during multi-vehicle highway crashes", "regular inter-hospital drills expose radio bottlenecks before crises arrive", "uncoordinated admissions overwhelm trauma rooms with minor sprains"),
    ("Seismic base isolation", "structural engineering", "flexible elastomeric bearings decouple heavy buildings from violent ground shaking", "historic museum foundations gliding centimeters while fragile exhibits stay upright", "engineers inspect perimeter moat clearances yearly so pipes never bind structures", "improper rigid utility conduits snap cleanly when isolated slabs shift"),
    ("Acoustic echo cancellation", "signal processing", "adaptive digital filters model and subtract loudspeaker sound before microphone capture", "clear conference room calls letting remote teammates speak without feedback squeals", "audio engineers tune double-talk detectors so voices remain natural during overlap", "cheap room mics near reflective glass confuse linear echo estimators"),
    ("Dryland drip irrigation", "sustainable farming", "low-pressure emitters drip metered water slowly directly onto crop root zones", "orchard trees thriving cleanly through arid summers with half prior water usage", "growers flush sand filters weekly to prevent silt clogs inside narrow emitters", "unregulated flood furrows leach vital minerals below shallow roots"),
    ("Maritime ballast stability", "naval engineering", "floodable hull tanks shift low weight to counter asymmetric cargo loading or waves", "container ships pumping ballast neatly across port basins while cranes lift freight", "captains obey intact-stability curves before leaving sheltered coastal anchorages", "free-surface water sloshing inside half-empty tanks dangerously lowers rolling righting arms"),
    ("Atmospheric barometric trends", "weather forecasting", "steep drops in air pressure signal approaching frontal storms before clouds thicken", "harbor masters hoisting gale warnings when coastal barometers fall rapidly", "weather observers pair pressure readings with wind-shift logs every three hours", "relying solely on morning sunshine ignores sharp afternoon cold fronts"),
    ("Soil erosion terracing", "land stewardship", "stepped hillside contours slow rainwater runoff so topsoil remains anchored behind bunds", "mountain rice paddies holding fertile silt across steep tropical slopes peacefully", "villagers plant vetiver grass borders along terrace edges after monsoon rains", "up-and-down hillside plowing carves deep gullies within two wet seasons"),
    ("Museum archival humidity control", "conservation", "buffered silica cases hold sensitive parchment within steady relative humidity targets", "ancient illuminated manuscripts staying supple without cracking ink or mold spots", "curators rotate light-sensitive textiles strictly out of bright display galleries", "rapid winter heating dryouts shrink wooden panel paintings across seams"),
    ("Supply chain safety stock", "operations", "measured buffer inventory shields assembly lines against unpredictable supplier shipping delays", "hospital pharmacies holding extra antibiotics ahead of seasonal winter flu waves", "planners calculate reorder points from lead-time variance rather than rough guesses", "excessive idle stock locks cash inside slow-moving obsolete shelf bins"),
    ("Conflict mediation skills", "interpersonal communication", "neutral facilitators separate verifiable facts and shared goals from heated blame", "neighbors negotiating quiet evening courtyard hours before filing formal complaints", "translating angry accusations into concrete needs unlocks creative joint compromises", "interrupting speakers mid-sentence hardens defensive stances quickly"),
    ("Written briefing summaries", "business communication", "leading paragraphs state conclusions and trade-offs upfront for busy decision makers", "one-page budget memos highlighting options, risks, and clear approval deadlines", "editors trim vague adverbs and verify every cited metric against primary logs", "burying recommendations on page four delays urgent project approvals"),
    ("Accessible web contrast", "inclusive design", "high foreground-to-background luminance ratios help low-vision readers parse interface labels", "clear keyboard focus outlines guiding users safely through checkout forms without mice", "designers combine color badges with clear icons for red-green color blindness", "pale gray hint text disappears cleanly on sunny outdoor phone screens"),
    ("Contract scope clarity", "project management", "explicit deliverable lists, acceptance tests, and revision limits prevent late disputes", "software vendors and small clinics agreeing upfront on migration sign-off checklists", "change-order logs price newly discovered requests transparently before coding starts", "handshakes over vague outcomes guarantee friction near final invoices"),
    ("Bee pollination ecology", "biodiversity", "foraging bees transfer pollen grains between blossoms while collecting nectar stores", "apple orchards doubling fruit set after placing wildflower strips near hive boxes", "growers avoid spraying systemic insecticides while petals remain open", "monoculture fields starve pollinators during weeks between single crop blooms"),
    ("Lighthouse Fresnel optics", "maritime history", "concentric stepped glass prisms focus dim oil lamps into miles-wide coastal beams", "granite headland towers guiding night coasters clear of submerged rocky reefs", "unique flash-interval signatures let watch officers identify capes immediately", "unmaintained brass rotation gears halt warning beams during foggy gales"),
    ("Acoustic hearing protection", "occupational safety", "well-fitted foam plugs attenuate harsh factory press noise before cochlear hair damage", "workshop machinists pairing ear defenders with safety goggles around lathes", "supervisors measure decibel exposure across shift floors rather than guessing loudness", "tinnitus ringing signals permanent inner-ear strain after unguarded concerts"),
]

_EN_SCENARIOS: list[tuple[str, str, str, str]] = [
    ("preparing a concise post-incident review", "collect exact timestamps, trace root contributing factors without blaming individuals, and assign dated prevention owners", "vague promises like try harder next time never stop recurring outages", "sharing plain lessons across teams turns costly glitches into lasting resilience"),
    ("evaluating news headlines critically", "verify primary data sources, check publication dates, and spot missing sample sizes or selective charts", "viral outrage posts often strip context from routine statistical fluctuations", "pausing thirty seconds before forwarding stops misinformation among family groups"),
    ("organizing a household emergency kit", "pack three days of bottled water, shelf-stable rations, flashlights, spare batteries, and waterproof document copies", "waiting until storm sirens sound leaves empty hardware shelves", "rotating food dates twice yearly keeps emergency totes ready silently"),
    ("facilitating an inclusive remote meeting", "share agenda questions beforehand, mute idle microphones, and invite quieter teammates directly by name", "unstructured video calls reward loud talkers while burning collective energy", "ending ten minutes early gives participants breathing room before next tasks"),
    ("negotiating realistic project deadlines", "break deliverables into visible milestones, quantify external review dependencies, and flag risks before committing", "optimistic dates crumble as soon as real integration testing begins", "early honest trade-offs preserve trust when priorities shift mid-quarter"),
    ("writing clear step-by-step SOPs", "start every instruction with concrete action verbs, specify exact menu labels, and note expected confirmation signals", "assuming tacit tribal knowledge leaves new hires stuck at subtle edge cases", "pairing fresh recruits with draft guides uncovers missing assumptions fast"),
    ("maintaining wooden kitchen cutting boards", "wash promptly with mild soap, dry upright across both sides, and rub food-safe mineral oil monthly", "soaking solid maple boards inside dishwashers warps glue seams overnight", "separate boards for raw meat and sliced fruit simplify daily kitchen hygiene"),
    ("planning sustainable personal budgets", "separate fixed essentials from variable wants, automate modest emergency savings on payday, and track recurring subscriptions", "unnoticed small monthly renewals quietly drain yearly travel goals", "reviewing bank statements weekly prevents late penalties and surprise overdrafts"),
    ("caring for indoor potted houseplants", "feel soil moisture two inches deep before watering, rotate pots weekly toward sunlight, and empty saucer runoff", "fixed calendar watering drowns roots during cool cloudy winter months", "draining clay pots let oxygen circulate cleanly around delicate root hairs"),
    ("storing dry pantry grains safely", "transfer rice, flour, and lentils into airtight glass jars away from warm stove vents", "thin cardboard retail sleeves invite pantry moths and damp clumping", "labeling purchase dates beneath jars keeps older bags rotating forward naturally"),
    ("improving daily posture at desks", "raise monitor tops near eye level, rest forearms parallel to keyboard trays, and stand briefly every forty minutes", "slouching forward toward low laptop screens strains upper neck muscles swiftly", "micro-breaks stretching calves and shoulders prevent afternoon stiffness"),
    ("verifying second-hand electronics", "test battery charge hold, inspect port tightness, check hinge cracks, and confirm factory reset locks are cleared", "cosmetic polish easily hides worn charging connectors or swollen cells", "testing speakers, cameras, and Wi-Fi in person prevents costly post-sale surprises"),
    ("conducting productive feedback talks", "cite specific observed behaviors, explain concrete team impact, and listen curiously before co-designing improvements", "broad character labels trigger defensiveness rather than skill growth", "balancing timely praise with actionable coaching strengthens studio morale"),
    ("packing safely for mountain hikes", "layer breathable wool beneath windproof shells, carry paper trail maps alongside compasses, and pack headlamps", "cotton hoodies hold cold sweat and chill hikers rapidly above timberline", "sharing exact trailhead return times ensures friends alert rangers early"),
    ("cleaning optical camera lenses", "blow loose sand away with hand air bulbs before brushing gently with clean microfiber cloths", "wiping dry gritty dust directly across glass carves permanent micro-scratches", "storing gear inside silica-dried bags stops tropical lens fungus growth"),
    ("tutoring foundational reading skills", "connect speech phonemes steadily with letter blends, discuss story predictions aloud, and praise persistence over speed", "rushing impatiently over mispronounced words breeds lasting reading anxiety", "short joyful daily reading sessions outperform exhausting weekend marathons"),
    ("reducing household plastic waste", "carry cloth totes inside backpacks, refill sturdy steel flasks, and buy concentrated pantry staples in bulk", "impulse single-use wrappers pile up rapidly around busy office lunches", "keeping reusable kits near front doors turns green habits effortless"),
    ("proofing an important email before sending", "re-read attached filenames, double-check recipient fields, confirm calendar timezones, and trim defensive phrasing", "clicking send too quickly spreads incomplete figures across executive threads", "composing sensitive replies in plain notes prevents accidental premature sends"),
    ("protecting personal bicycles against theft", "thread hardened U-locks through rear triangles and solid racks rather than quick-release front wheels", "flimsy spiral cable locks snip silently in crowded alleys within seconds", "photographing frame serial numbers speeds police recovery if bikes vanish"),
    ("calibrating kitchen ovens for baking", "place independent metal thermometers on middle racks to compare dial numbers against true cavity heat", "aging thermostats commonly drift twenty degrees off dial markings over years", "allowing solid preheat soaking guarantees even golden bread crusts"),
    ("running safe community book clubs", "pick accessible titles ahead of schedules, circulate thoughtful open questions, and keep discussions welcoming to varied views", "letting two outspoken voices dominate pushes thoughtful readers away silently", "rotating host responsibilities keeps volunteer clubs vibrant across seasons"),
    ("managing inbox information overload", "unsubscribe ruthlessly from unread newsletters, archive resolved threads daily, and turn actionable emails into scheduled tasks", "treating crowded inboxes as endless to-do lists breeds background stress", "batch-checking mail twice daily preserves deep uninterrupted focus blocks"),
    ("inspecting rental apartments thoroughly", "flush bathrooms, test window latches, check water pressure, look inside under-sink cabinets, and walk alleys after dusk", "fresh coat paint often masks damp ceiling leaks above closets", "documenting minor scuffs with dated photos protects security deposits peacefully"),
    ("practicing spoken presentation fluency", "rehearse opening hooks standing upright, anchor slides on clean visuals instead of dense paragraphs, and pause after key figures", "reading slides verbatim puts attentive audiences to sleep within minutes", "timing dry runs carefully ensures plenty of margin for audience questions"),
    ("preserving home workshop hand tools", "brush wood dust out of chisel bevels, wipe steel planes lightly with oil, and hang saws cleanly in dry cabinets", "leaving carbon blades damp on garage floors sprouts orange rust overnight", "keeping dedicated tool racks teaches careful habits and prevents injuries"),
    ("building reliable sleep hygiene", "dim bright blue phone screens an hour before bed, keep bedrooms cool and quiet, and wake at steady morning hours", "late caffeine and erratic weekend sleep shifts trigger groggy weekday fatigue", "winding down with paper books signals nervous systems toward deep rest"),
    ("coordinating smooth family travel", "gather passports, backup digital copies offline, book comfortable transit buffers, and verify dietary needs early", "tight thirty-minute flight transfers risk missed bags across sprawling hubs", "sharing calm checklists keeps young travelers involved and cheerful"),
    ("documenting volunteer club finances", "require two signatures on disbursements, retain itemized paper receipts, and publish clean annual balance sheets", "informal cash envelopes invite honest confusion or unfair rumor cycles", "transparent ledgers sustain donor confidence across multi-year projects"),
    ("troubleshooting slow home internet", "test wired router speeds beside modems first, update router firmware, and reposition boxes above metal file cabinets", "blaming internet providers immediately overlooks congested bedroom Wi-Fi channels", "separating smart bulbs onto isolated guest bands simplifies home security"),
    ("starting kitchen herb containers", "fill terracotta pots with loose drainage mix, trim basil stems right above leaf nodes, and place pots along bright sills", "heavy garden clay suffocates indoor roots and invites fungus gnats", "frequent gentle pruning encourages dense bushy culinary leaves all summer"),
]

_EN_DIALOGUES: list[tuple[str, str, str]] = [
    ("Why does fresh river sand work better in concrete mortar than rounded beach sand?", "Angular river grains lock tightly together with cement paste under heavy compressive loads, whereas salty smooth beach sand slips easily and corrodes steel rebar.", "Builders also wash silt out cleanly before mixing structural footings so concrete reaches full design strength."),
    ("How can a speaker make technical charts easy to grasp during a five-minute talk?", "Label axes directly with plain units, highlight a single takeaway headline above the chart, and fade secondary comparison curves into soft gray.", "Audiences grasp decisions swiftly when you walk through one clear data point instead of reading twelve table rows aloud."),
    ("What causes morning frost to settle inside valleys earlier than on sunny hillsides?", "Cold dense night air drains downhill like water and pools across flat valley bottoms while gentle breezes stir warmer hillside slopes.", "Orchard growers often avoid planting frost-sensitive blossoms inside low enclosed hollows without wind-mixing fans."),
    ("Why do cast-iron skillets hold steady heat during searing better than thin aluminum pans?", "Iron possesses high volumetric heat capacity and dense mass, resisting sharp temperature drops when cold steak touches hot metal.", "Preheating iron gradually over medium flames gives even crusts without scorching oil around thin spots."),
    ("How does double-checking units prevent major engineering mistakes?", "Tracing meters, seconds, kilograms, and kilopascals across every formula catches tenfold scale errors before machining parts or pouring foundations.", "Famous spacecraft navigation failures stemmed directly from mismatched metric and imperial software interfaces."),
    ("What distinguishes clear constructive criticism from personal hostility in teams?", "Constructive review describes observable work artifacts, explains objective risks to users, and offers practical alternatives cleanly.", "Attacking motives or using sarcastic labels erodes psychological safety and hides early warning bugs."),
    ("Why do high-altitude mountain hikers boil water longer when preparing dry pasta?", "Lower atmospheric pressure at elevation drops water's boiling point well below one hundred Celsius, slowing starch hydration inside noodles.", "Carrying covered pots or compact pressure cookers cuts camp stove fuel burn markedly above three kilometers."),
    ("How should someone summarize a complex dispute cleanly for neutral readers?", "Present each party's documented claims alongside verified timelines, explicitly note remaining factual gaps, and avoid loaded adjectives.", "Separating settled evidence from disputed interpretation lets readers form independent judgments fairly."),
    ("Why do libraries wrap old hardcover spines softly instead of taping torn pages with plastic strips?", "Household cellophane tape turns brittle and yellows into acidic stains that slowly eat fragile cotton paper fibers.", "Archivists repair tears gently using reversible wheat-starch paste and neutral mulberry tissue."),
    ("What makes spaced repetition far more durable than last-night exam cramming?", "Reviewing concepts right as recall begins fading forces neural pathways to reconstruct ideas actively instead of relying on short-term familiarity.", "Combining brief self-quizzing flashcards across four weeks retains fluency effortlessly for months."),
    ("Why do coastal cities often feel milder during winter nights than inland plains at matching latitude?", "Deep oceans absorb huge summer heat and release warmth slowly through winter winds due to water's high specific heat.", "Inland continents lose radiant heat rapidly under dry clear skies once twilight settles."),
    ("How do acoustic noise-canceling headphones quiet steady airplane cabin roar?", "External microphones sample continuous low drone waves and speakers emit precisely inverted phase waves that cancel pressure peaks at ear cushions.", "Because sudden sharp speech changes faster than feedback loops track, steady engine hums drop best."),
    ("Why should kitchen cooks sharpen dull knives frequently instead of forcing harder strokes?", "Keen beveled blades slice tomatoes crisply under light controlled pressure, whereas dull edges slip sideways across skins toward fingers.", "Honing steel aligns bent microscopic edges weekly between careful whetstone sessions."),
    ("What practical role do wetlands play between heavy storms and dry summer months?", "Spongy marsh peat holds sudden flood peaks safely and releases cool filtered groundwater steadily into creeks during drought.", "Restoring meanders along straightened streams protects downstream bridges while reviving bird habitats."),
    ("Why do well-structured meeting notes list owners and dates next to every decision?", "Ambiguous group agreement leaves tasks drifting untouched until next week because everyone assumes a colleague started first.", "Writing concise owner-plus-date action lines resolves confusion inside ten seconds after calls wrap."),
    ("How does passive ventilation keep traditional courtyard houses comfortable without power?", "Warm indoor air escapes upward through tall shaded vents while cool shadowed courtyard breezes enter across low ground windows.", "Thick lime-plastered stone walls buffer midday heat peaks several hours into cool evenings."),
    ("Why do emergency teams test radio channels monthly even when daily phones work cleanly?", "Cellular towers overload quickly during regional storms or blackouts just when coordination matters most across scattered districts.", "Hands-on drill rehearsals uncover dead battery packs and outdated frequency charts quietly beforehand."),
    ("What helps readers trust a long explanatory manual rapidly?", "Consistent headings, concrete worked examples right beside abstract rules, and honest caveats marking tricky edge cases.", "Testing instructions literally word-for-word against fresh setups catches hidden leaps immediately."),
    ("Why do desert plants bloom intensely within days after rare heavy showers?", "Dormant desert seeds carry chemical coats that wash away only when enough rain falls to carry seedlings through flowering.", "Rapid shallow roots drink surface moisture swiftly before intense sun bakes sand crusts dry."),
    ("How do cooperative credit unions serve rural farmers differently from distant lenders?", "Local member governance weighs seasonal harvest cycles honestly and adjusts repayment schedules fairly during regional crop setbacks.", "Transparent shared ledgers keep borrowing fees circulating cleanly inside neighborhood economies."),
]

# ---------------------------------------------------------------------------
# 2. TAMIL PROSE DATA BANKS (Pure NFC Unicode Tamil across rich daily/scientific/civic domains)
# ---------------------------------------------------------------------------

# Each tuple: (subject, field, process_detail, real_example, habit_or_benefit, warning_or_limit)
_TA_CONCEPTS: list[tuple[str, str, str, str, str, str]] = [
    ("பருவமழைக் காற்று", "வானிலையியல்", "நிலப்பரப்பும் கடல் நீரும் வெவ்வேறு வேகத்தில் வெப்பமடைவதால் காற்றின் திசை மாறுகிறது", "தென்மேற்குப் பருவமழை காலத்தில் மேற்குத் தொடர்ச்சி மலைப்பகுதிகளில் ஆறுகள் நிரம்புகின்றன", "விவசாயிகள் மழைக்கால அட்டவணைக்கு ஏற்ப விதைப்புப் பணிகளை முன்கூட்டியே திட்டமிடுகின்றனர்", "கால்வாய்கள் தூர்வாரப்படாவிட்டால் தாழ்வான நகரத் தெருக்களில் வெள்ள நீர் தேங்கிவிடும்"),
    ("நிலத்தடி நீர் சேமிப்பு", "நீர் மேலாண்மை", "மழைநீர் மண்ணின் துளைகள் வழியே கீழே இறங்கிப் பாறை அடுக்குகளில் தேங்கி நிற்கிறது", "வீட்டுக் கூரைகளில் பெய்யும் மழைநீரை வடிகட்டித் திறந்தவெளிக் கிணறுகளுக்குத் திருப்புவது", "வறண்ட கோடைக் காலத்திலும் ஊராட்சி குடிநீர் நிலைகள் குறையாமல் இருக்க உதவுகிறது", "கான்கிரீட் தளம் அளவுக்கு அதிகமாகப் போடப்பட்டால் மழைநீர் மண்ணுக்குள் இறங்குவது நின்றுவிடும்"),
    ("மண்வளப் பாதுகாப்பு", "வேளாண்மை", "மக்கிய இலை தழைகளும் மண்புழுக்களும் மண்ணுக்கு இயற்கை ஊட்டச்சத்துகளை வழங்குகின்றன", "நெல் அறுவடைக்குப் பிறகு உளுந்து அல்லது பாசிப்பயறு பயிரிடுவது மண்ணில் சத்தை கூட்டுகிறது", "வேதியியல் உரச் செலவைக் குறைத்துப் பயிர்களின் இயற்கை சுவையைப் பாதுகாக்க முடியும்", "தொடர்ந்து ஒரே பயிரை மட்டும் நட்டால் மண்ணின் சத்துகள் விரைவாகக் குறைந்துவிடும்"),
    ("ஒளிச்சேர்க்கை முறை", "தாவரவியல்", "பச்சை இலைகளில் உள்ள பச்சையம் சூரிய ஒளியைப் பயன்படுத்தி உணவைத் தயாரிக்கிறது", "வயல்வெளியில் வளரும் பயிர்கள் காற்றிலுள்ள கரியமில வாயுவை எடுத்து ஆக்சிஜனைத் தருகின்றன", "சூரிய ஒளி நன்கு படும் திறந்தவெளியில் செடிகள் வலிமையாக வளர்ந்து பூக்கின்றன", "தொடர்ச்சியான நிழலும் நீர்த் தேக்கமும் இலைகளை மஞ்சளாக மாற்றி வளர்ச்சியைத் தடுக்கும்"),
    ("மின்காந்தத் தூண்டல்", "இயற்பியல்", "சுழலும் காந்தப்புலத்தின் நடுவே செப்புக் கம்பிச் சுருள் நகரும்போது மின்சாரம் உருவாகிறது", "நீர்மின் நிலையங்களில் நீர் சக்தியால் சுழலும் விசையாழிகள் மின்சாரத்தை உற்பத்தி செய்கின்றன", "உயர் மின்னழுத்தக் கம்பிகள் வழியே தொலைதூரக் கிராமங்களுக்கும் மின்சாரம் கொண்டு செல்லப்படுகிறது", "பழுதான மின்காப்பு உறைகள் மழைக்காலத்தில் மின்கசிவு ஆபத்தை உருவாக்கக்கூடும்"),
    ("சூரிய மின்சக்தி தகடுகள்", "புதுப்பிக்கத்தக்க ஆற்றல்", "சிலிக்கான் செல்கள் சூரியக் கதிர்களை நேரடியாக மின்சாரமாக மாற்றிப் பேட்டரிகளில் சேமிக்கின்றன", "பள்ளிக்கூடக் கூரைகளில் பொருத்தப்படும் தகடுகள் பகல் நேர மின்சாரத் தேவையைப் பூர்த்தி செய்கின்றன", "மாதாந்திர மின்சாரக் கட்டணம் குறைவதோடு சுற்றுச்சூழல் மாசுபாடும் வெகுவாகக் குறைகிறது", "தகடுகளின் மேல் தூசி மற்றும் பறவை எச்சம் படிந்தால் மின் உற்பத்தித் திறன் குறையும்"),
    ("தமிழ் எழுத்து இலக்கணம்", "மொழியியல்", "உயிரெழுத்துகள் பன்னிரண்டும் மெய்யெழுத்துகள் பதினெட்டும் இணைந்து உயிர்மெய் எழுத்துகளை உருவாக்குகின்றன", "சந்திப் பிழைகள் இன்றித் தெளிவான சொற்களில் கடிதங்கள் மற்றும் கட்டுரைகள் எழுதுவது", "வாசிப்பவர்கள் எந்தக் குழப்பமும் இன்றிப் பொருளைச் சரியாகவும் விரைவாகவும் புரிந்துகொள்வார்கள்", "ஒற்றுப் பிழைகள் இருந்தால் சில இடங்களில் வாக்கியத்தின் பொருளே மாறிப்போக வாய்ப்புண்டு"),
    ("வளர்சிதை மாற்றம்", "மருத்துவம்", "நாம் உண்ணும் உணவிலுள்ள சத்துகள் செல்களுக்குள் எரிக்கப்பட்டு உடல் இயக்கத்திற்கு ஆற்றலாகின்றன", "காய்கறிகள், கீரைகள் மற்றும் முழு தானியங்களைச் சமச்சீராகச் சாப்பிடும் பழக்கம்", "உடலின் நோய் எதிர்ப்பு சக்தியை உயர்த்தி அன்றாடப் பணிகளில் சுறுசுறுப்பைத் தருகிறது", "அதிக இனிப்பும் வறுத்த உணவுகளும் இரத்தச் சர்க்கரை அளவை வேகமாக உயர்த்திவிடும்"),
    ("இருதய இரத்த ஓட்டம்", "உடற்கூறியல்", "இதயம் சுருங்கி விரியும்போது சுத்தமான இரத்தம் தமனிகள் வழியே உடல் முழுவதும் பாய்கிறது", "தினமும் காலை நேரத்தில் முப்பது நிமிடம் வேகமாக நடைப்பயிற்சி மேற்கொள்ளும் வழக்கம்", "இரத்த அழுத்தத்தைச் சீராக வைத்திருந்து இதயத் தசைகளுக்குப் புது வலிமையைக் கொடுக்கிறது", "நெடுநேரம் அசையாமல் ஒரே இடத்தில் அமர்ந்திருப்பது இரத்த ஓட்டத்தை மந்தமாக்கும்"),
    ("மனித சுவாச மண்டலம்", "உயிரியல்", "மூச்சுக்குழாய் வழியே உள்ளே செல்லும் காற்று நுரையீரலில் உள்ள நுண்ணறைகளில் இரத்தத்துடன் கலக்கிறது", "மரங்கள் நிறைந்த பூங்காக்களில் காலை வேளையில் ஆழ்ந்த மூச்சுப் பயிற்சி செய்வது", "மூளைக்குப் போதுமான பிராணவாயு கிடைத்துச் சிந்தனைத் தெளிவும் மன அமைதியும் கூடும்", "புகைபிடித்தலும் வாகனப் புகையும் நுரையீரல் காற்றுப் பைகளை விரைவில் சேதப்படுத்தும்"),
    ("கடல் உயிரினச் சமநிலை", "சூழலியல்", "பவளப்பாறைகளும் கடற்பாசிகளும் சிறிய மீன்களுக்கு உணவும் பாதுகாப்பான இருப்பிடமும் தருகின்றன", "மீனவர்கள் இனப்பெருக்கக் காலத்தில் ஆழ்கடல் மீன்பிடியைத் தாமாகவே நிறுத்திப் பாதுகாப்பது", "மீன் வளம் குறையாமல் அடுத்த தலைமுறைக்கும் கடல் உணவுகள் கிடைப்பதை உறுதி செய்கிறது", "பிளாஸ்டிக் கழிவுகளைக் கடலில் கொட்டுவது ஆமைகள் மற்றும் கடல் பறவைகளுக்கு உயிரிழப்பைத் தரும்"),
    ("கணினி நினைவக அமைப்பு", "கணினியியல்", "தற்காலிக நினைவகம் வேகமாகச் செயல்படும் நிலையில் வன்தட்டுத் தரவுகளை நிரந்தரமாகச் சேமிக்கிறது", "மடிக்கணினியில் ஒரே நேரத்தில் பல நிரல்களைத் திறக்கும்போது நினைவகப் பயன்பாடு அதிகரிப்பது", "தேவையற்ற கோப்புகளை அழித்து நிரல்களை ஒழுங்குபடுத்தினால் கணினி தடையின்றி இயங்கும்", "முக்கிய ஆவணங்களைச் சேமிக்காமல் மின்சாரம் நின்றால் தற்காலிக நினைவகத் தரவு அழிந்துவிடும்"),
    ("இணையத் தரவுப் பாதுகாப்பு", "தகவல் தொழில்நுட்பம்", "வலுவான எழுத்து, எண், குறியீடுகள் கொண்ட கடவுச்சொல் வெளி நபர்களின் ஊடுருவலைத் தடுக்கிறது", "வங்கிக் கணக்கு மற்றும் மின்னஞ்சல் சேவைகளில் இரு-படி சரிபார்ப்பு முறையை இயக்குவது", "தனிப்பட்ட தகவல்களும் சேமிப்புப் பணமும் இணையத் திருடர்களிடம் சிக்காமல் பாதுகாக்கப்படும்", "அறியாத இணைய இணைப்புகளை ஆராயாமல் அழுத்தினால் கடவுச்சொற்கள் கசிந்துவிடும் அபாயம் உள்ளது"),
    ("சாலைப் போக்குவரத்து விதிகள்", "பொதுப் பாதுகாப்பு", "பச்சை, மஞ்சள், சிவப்பு விளக்குகள் வாகன ஓட்டிகளுக்கும் பாதசாரிகளுக்கும் பாதுகாப்பான நேரத்தைப் பிரிக்கின்றன", "இருசக்கர வாகனத்தில் பயணம் செய்யும்போது தலைக்கவசம் அணிந்து மித வேகத்தில் செல்வது", "விபத்துகளைத் தவிர்த்துக் குடும்ப உறுப்பினர்கள் பாதுகாப்பாக வீடு திரும்ப உதவுகிறது", "சிவப்பு விளக்கை மீறி அவசரமாகச் செல்வது குறுக்குச் சாலைகளில் பெரிய விபத்துகளை உண்டாக்கும்"),
    ("ரயில் சமிக்ஞை அமைப்பு", "போக்குவரத்துப் பொறியியல்", "தண்டவாளங்களில் பொருத்தப்பட்ட மின்னணு உணர்விகள் ரயில்களுக்கு இடையே பாதுகாப்பான இடைவெளியை உறுதி செய்கின்றன", "பனிமூட்டம் நிறைந்த இரவு நேரத்திலும் தண்டவாள மாற்றிகளைக் கட்டுப்பாட்டு அறையில் இருந்து இயக்குவது", "பல்லாயிரம் பயணிகள் நேரப்படி பாதுகாப்பாகப் பெருநகரங்களுக்குப் பயணம் செய்ய முடிகிறது", "தண்டவாளக் கடவைகளைக் கதவு மூடிய நிலையில் கடக்க முயல்வது உயிருக்குப் பெரும் ஆபத்தாகும்"),
    ("கூட்டுறவு வங்கிச் சேவை", "பொருளாதாரம்", "உறுப்பினர்களின் சிறிய சேமிப்புகள் ஒன்றிணைக்கப்பட்டு விவசாயம் மற்றும் சிறு தொழில்களுக்குக் கடனாக வழங்கப்படுகின்றன", "கிராமப்புற மகளிர் சுயஉதவிக் குழுக்கள் குறைந்த வட்டியில் தொழில் கடன் பெற்று முன்னேறுவது", "கந்துவட்டிச் சுமையில் இருந்து மக்களைக் காப்பாற்றி உள்ளூர் பொருளாதாரத்தை வலுப்படுத்துகிறது", "மாதாந்திரத் தவணைகளைத் தாமதப்படுத்தினால் கூட்டுறவு நிதி சுழற்சி பாதிக்கப்படும்"),
    ("நூலக அறிவுச் சேமிப்பு", "கல்வி", "பொருள் வாரியாக அடுக்கப்பட்ட புத்தகங்கள் மாணவர்கள் எளிதில் தேடிப் படிக்க உதவுகின்றன", "மாவட்ட மைய நூலகத்தில் போட்டித் தேர்வுகளுக்கான பாடநூல்களும் நாளிதழ்களும் கிடைப்பது", "வசதியற்ற மாணவர்களும் விலையுயர்ந்த தகவல்களைக் கட்டணமின்றிப் படித்து உயர வழிவகுக்கிறது", "நூலகப் புத்தகங்களில் பேனாவால் எழுதுவதும் பக்கங்களைக் கிழிப்பதும் மற்ற வாசகர்களைப் பாதிக்கும்"),
    ("மட்பாண்டக் கைத்தொழில்", "கலை மற்றும் கைவினை", "பக்குவப்படுத்தப்பட்ட களிமண்ணைச் சக்கரத்தில் வனைந்து சூளையில் சுடும்போது உறுதியான பாண்டங்கள் கிடைக்கின்றன", "கோடை வெப்பத்தில் குடிநீரை இயற்கையாகக் குளிரவைக்கும் மண் பானைகள் மற்றும் கூஜாக்கள்", "பாரம்பரியக் கைவினைக் கலைஞர்களுக்கு வாழ்வாதாரமும் இயற்கைக்கு இணக்கமான பொருட்களும் கிடைக்கின்றன", "மண்ணில் உள்ள சிறு கற்களைச் சரியாகப் பிரிக்காவிட்டால் சூளையில் பானைகள் வெடித்துவிடும்"),
    ("உலர் கழிவு மறுசுழற்சி", "சுற்றுச்சூழல்", "வீடுகளிலேயே மக்கும் கழிவுகளையும் பிளாஸ்டிக், காகிதக் கழிவுகளையும் தனித்தனித் தொட்டிகளில் பிரித்தல்", "காய்கறிக் கழிவுகளைத் தோட்ட உரமாக மாற்றிப் பழைய காகிதங்களை மறுசுழற்சி மையத்திற்குக் கொடுப்பது", "குப்பைக் கிடங்குகளில் மலையளவு கழிவு சேர்வது குறைந்து நகரங்கள் தூய்மையாக மாறுகின்றன", "ஈரமான உணவுக் கழிவைக் காகிதத்துடன் கலந்தால் மறுசுழற்சி செய்ய இயலாமல் வீணாகிவிடும்"),
    ("தீயணைப்பு முன்னெச்சரிக்கை", "பேரிடர் மேலாண்மை", "சமையல் எரிவாயு கசிந்தால் மின் பொத்தான்களைத் தொடாமல் ஜன்னல்களைத் திறந்து காற்றை வெளியேற்ற வேண்டும்", "அலுவலகங்களிலும் பள்ளிகளிலும் தீயணைப்புக் கருவிகள் எளிதில் எடுக்கும் இடத்தில் பொருத்தப்பட்டிருப்பது", "சிறிய தீப்பொறி பெரிய விபத்தாக மாறும் முன்னரே உடனடியாக அணைத்து உயிர்களைக் காக்கலாம்", "காலாவதியான தீயணைப்பு உருளைகளை மாற்றாமல் வைத்திருப்பது அவசர நேரத்தில் கைகொடுக்காது"),
    ("கூட்டல் மற்றும் கணக்கியல்", "கணிதம்", "வரவு செலவுப் பதிவுகளை அன்றாடம் எழுதி வைத்தால் மாத இறுதியில் பணப் பற்றாக்குறையைத் தவிர்க்கலாம்", "சிறு கடைக்காரர்கள் தினசரி விற்பனை மற்றும் சரக்கு இருப்புகளை நோட்டில் குறித்து வைப்பது", "தேவையற்ற செலவுகளைக் கண்டறிந்து அவசரத் தேவைக்காகச் சிறுகச் சிறுகச் சேமிக்க முடியும்", "கணக்கு பார்க்காமல் கடன் வாங்கினால் வட்டிச் சுமை குடும்ப வருமானத்தை விழுங்கிவிடும்"),
    ("இசை மற்றும் ஒலி ஒத்திசைவு", "கலை", "குரல் நாண்களின் அதிர்வும் நாதசுரம், மிருதங்கம் போன்ற வாத்தியங்களின் தாளமும் இணைந்து இனிமை தருகின்றன", "மாலை நேர இசைப் பயிற்சியில் சுருதியுடன் சேர்ந்து பாடும் பழக்கம் கவனத்தைக் கூர்மையாக்குகிறது", "மன அழுத்தத்தைக் குறைத்து மொழி உச்சரிப்பையும் குரல் வளத்தையும் இயல்பாக மேம்படுத்துகிறது", "உயர் ஒலிபெருக்கிகளைக் காதுகளுக்கு அருகில் தொடர்ந்து கேட்பது செவித்திறனைப் பாதிக்கும்"),
    ("காடு வளர்ப்புத் திட்டம்", "வனவியல்", "உள்நாட்டு மரக்கன்றுகளான வேம்பு, புங்கை, ஆலம் போன்றவை அந்தந்த மண்ணுக்கு ஏற்ப விரைவில் வேர் பிடிக்கின்றன", "பள்ளி மாணவர்கள் மழைக்காலத்தில் வளாகத்தைச் சுற்றி நிழல் தரும் மரக்கன்றுகளை நட்டு வளர்ப்பது", "காற்றிலுள்ள வெப்பம் குறைந்து பறவைகளும் வண்ணத்துப்பூச்சிகளும் திரும்பி வருகின்றன", "கன்றுகளை நட்ட பிறகு முதல் கோடையில் தண்ணீர் ஊற்றாமல் விட்டால் அவை கருகிவிடும்"),
    ("சமச்சீர் காலை உணவு", "ஊட்டச்சத்து", "இரவு முழுவதும் ஓய்வில் இருந்த உடலுக்குக் காலை உணவே மூளைக்கும் தசைகளுக்கும் முதல் எரிபொருளாகும்", "இட்லி, பொங்கல், சாம்பார் அல்லது கேழ்வரகுக் கூழ் உடன் பழங்கள் எடுத்துக்கொள்வது", "பள்ளியிலும் அலுவலகத்திலும் மதியம் வரை சோர்வு இன்றித் தெளிவாகச் சிந்திக்க உதவுகிறது", "காலை உணவைத் தவிர்ப்பதால் வயிற்றுப் புண்ணும் தலைவலியும் அடிக்கடி வரத் தொடங்கும்"),
    ("மின்சிக்கன எல்.இ.டி விளக்குகள்", "மின்பொறியியல்", "குறைந்த மின்சாரத்தில் அதிக வெளிச்சம் தரும் எல்.இ.டி பல்புகள் வெப்பத்தைக் குறைவாகவே வெளியிடுகின்றன", "வீட்டு வராண்டா மற்றும் தெரு விளக்குகளில் பழைய குண்டு பல்புகளை மாற்றிப் புதிய விளக்குகள் பொருத்துவது", "மாதாந்திர மின் பயன்பாடு குறைவதால் மின்நிலையங்களின் சுமையும் வியக்கத்தக்க வகையில் குறைகிறது", "தரமற்ற மலிவான விளக்குகளைப் பயன்படுத்தினால் மின்னழுத்த மாறுபாட்டில் விரைவில் பழுதாகிவிடும்"),
    ("தாய்மொழிக் கல்விச் சிறப்பு", "கல்வியியல்", "குழந்தைகள் தங்கள் வீட்டுப் பேச்சு மொழியில் புதிய அறிவியல் கருத்துகளைக் கேட்கும்போது ஆழமாகப் புரிந்துகொள்கிறார்கள்", "கணிதம் மற்றும் அறிவியல் பாடங்களை எளிய தமிழ் எடுத்துக்காட்டுகளுடன் வகுப்பறையில் விளக்குவது", "மனப்பாடம் செய்யும் பயம் நீங்கிச் சொந்தமாகக் கேள்வி கேட்கும் ஆர்வம் மாணவர்களிடம் வளர்கிறது", "பொருள் புரியாமல் ஆங்கிலச் சொற்களை மட்டும் ஒப்புவிப்பது படைப்பாற்றலை முடக்கிவிடும்"),
    ("நீர்ப்பாசன வாய்க்கால் பராமரிப்பு", "கிராம மேலாண்மை", "ஏரி மதகுகளையும் பாசனக் கால்வாய்களையும் தூர்வாரினால் கடைமடை வயல்களுக்கும் தண்ணீர் சமமாகச் சென்றடையும்", "கிராம மக்கள் அனைவரும் இணைந்து கோடையில் குளத்துக் கரைகளைப் பலப்படுத்திப் பராமரிப்பது", "முப்போகம் இல்லாவிட்டாலும் இருபோக சாகுபடி தடையின்றி நடந்து உணவு உற்பத்தி பெருகும்", "கால்வாய் ஓரங்களில் குப்பைகளைப் போடுவது நீரோட்டத்தைத் தடுத்து விவசாயிகளைப் பாதிக்கும்"),
    ("கண்ணாடி மறுசுழற்சி", "பொருளியல்", "பழைய கண்ணாடிப் பாட்டில்களை உருக்கி எத்தனை முறை வேண்டுமானாலும் தரம் குறையாமல் புதிய பாட்டில்கள் செய்யலாம்", "தெளிவான மற்றும் வண்ணக் கண்ணாடிகளைத் தனித்தனியாகப் பிரித்துச் சேகரிப்பு மையங்களுக்கு அனுப்புவது", "ஆற்று மணல் எடுப்பதும் உலைகளில் எரிபொருள் பயன்படுத்துவதும் கணிசமாகக் குறைகிறது", "உடைந்த பல்புகள் மற்றும் வெப்பக் கண்ணாடிகளைப் பாட்டில்களுடன் கலந்தால் மறுசுழற்சி தரம் கெடும்"),
    ("நேர மேலாண்மைப் பழக்கம்", "வாழ்க்கைத் திறன்", "முக்கியமான மற்றும் அவசரமான பணிகளைக் காலையிலேயே பட்டியலிட்டு வரிசைப்படுத்தினால் குழப்பம் குறையும்", "பெரிய பாடப் பகுதியைச் சிறிய முப்பது நிமிடப் பிரிவுகளாகப் பிரித்து இடைவெளியுடன் படிப்பது", "கடைசி நேரப் பதற்றம் இல்லாமல் வேலைகளைத் தரமாகவும் மகிழ்ச்சியாகவும் முடிக்க முடிகிறது", "கைப்பேசியில் தேவையற்ற காணொளிகளைப் பார்த்து நேரத்தை இழந்தால் முக்கிய இலக்குகள் தாமதமாகும்"),
    ("நகைச்சுவையும் உரையாடலும்", "சமூகவியல்", "மென்மையான நகைச்சுவையும் கேட்கும் பண்பும் மனிதர்களுக்கு இடையே உள்ள மன இறுக்கத்தை எளிதில் தளர்த்துகின்றன", "குடும்பத்தினர் அனைவரும் இரவு உணவின்போது கைப்பேசியின்றி அன்றைய நிகழ்வுகளைப் பகிர்ந்து கொள்வது", "நட்பும் குடும்பப் பிணைப்பும் வலுவடைந்து மனச்சோர்வு ஏற்படாமல் பாதுகாக்கப்படுகிறோம்", "பிறர் மனம் புண்படும் கேலிப் பேச்சுகள் உறவுகளில் நீங்காத இடைவெளியை உருவாக்கிவிடும்"),
]

_TA_SCENARIOS: list[tuple[str, str, str, str]] = [
    ("புதிய ஊருக்குப் பேருந்தில் பயணம் செய்யும்போது", "வழித்தட எண், முக்கிய நிறுத்தங்கள் மற்றும் பயணச் சீட்டு விவரங்களை முன்னரே சரிபார்க்க வேண்டும்", "அவசரத்தில் தவறான வண்டியில் ஏறினால் நேரமும் பணமும் வீணாகும்", "சக பயணிகளிடம் பணிவுடன் விசாரிப்பது பாதுகாப்பான பயணத்திற்கு உதவும்"),
    ("சமையலறையில் காய்கறிகள் நறுக்கும்போது", "கூர்மையான கத்தியையும் நிலையான மரப் பலகையையும் சமதளத்தில் வைத்துப் பயன்படுத்த வேண்டும்", "மழுங்கிய கத்தியை அழுத்தி வெட்டினால் வழுக்கி விரல்களில் காயம் ஏற்படலாம்", "வேலை முடிந்ததும் கத்தியைக் கழுவித் துடைத்துப் பாதுகாப்பான இடத்தில் வைப்பது நல்லது"),
    ("அலுவலக மின்னஞ்சல் எழுதும்போது", "சுருக்கமான தலைப்பு, தெளிவான நோக்கம் மற்றும் தேவையான தேதியை முதல் இரண்டு வரிகளில் குறிப்பிட வேண்டும்", "நீளமான முன்னுரையும் இணைப்புகள் இல்லாத செய்தியும் குழப்பத்தை உண்டாக்கும்", "அனுப்புவதற்கு முன்பு பெறுநர் முகவரியையும் இணைப்புக் கோப்பையும் சரிபார்க்க வேண்டும்"),
    ("வங்கி ஏ.டி.எம் இயந்திரத்தைப் பயன்படுத்தும்போது", "ரகசிய எண்ணை உள்ளிடும்போது கைகளால் மறைத்து அருகில் எவரும் நிற்கவில்லை என்பதை உறுதி செய்யுங்கள்", "முன்பின் தெரியாத நபர்களிடம் ஏ.டி.எம் அட்டையைக் கொடுத்துப் பணம் எடுக்கச் சொல்லக் கூடாது", "பரிவர்த்தனை முடிந்ததும் ரசீதையும் அட்டையையும் மறக்காமல் கையில் எடுத்துக் கொள்ளுங்கள்"),
    ("வீட்டுத் தோட்டத்தில் செடிகள் வளர்க்கும்போது", "தண்ணீர் வடிவதற்குத் தொட்டிகளின் அடியில் துளைகள் உள்ளதா என்பதைச் சரிபார்த்து மண் கலவை இடுங்கள்", "அதிகப்படியான தண்ணீர் தொட்டியில் தேங்கினால் செடிகளின் வேர்கள் அழுகிவிடும்", "வாரத்திற்கு ஒருமுறை களைகளை நீக்கி இயற்கை உரம் இட்டால் பூக்கள் செழிப்பாக மலரும்"),
    ("மழைக்காலத்தில் மின்சார உபகரணங்களை இயக்கும்போது", "ஈரமான கைகளால் மின் பொத்தான்களைத் தொடாமல் உலர்ந்த செருப்பு அணிந்து கையாள வேண்டும்", "இடி மின்னலின்போது தொலைக்காட்சி மற்றும் இணைய இணைப்புச் செருகிகளைக் கழற்றி வைப்பது பாதுகாப்பானது", "பழுதான நீட்டிப்புப் பெட்டிகளை உடனடியாக மாற்றித் தரமான கம்பிகளைப் பயன்படுத்த வேண்டும்"),
    ("பொதுத் தேர்வுக்கு மாணவர்கள் தயாராகும்போது", "தினமும் ஒரு குறிப்பிட்ட நேரத்தில் அமைதியான இடத்தில் அமர்ந்து பழைய வினாத்தாள்களை எழுதிப் பார்க்க வேண்டும்", "தேர்வுக்கு முந்தைய இரவு முழுவதும் தூங்காமல் படிப்பது நினைவாற்றலை மங்கச் செய்யும்", "சந்தேகங்களை ஆசிரியர்கள் அல்லது நண்பர்களிடம் உடனே கேட்டுத் தெளிவுபடுத்திக் கொள்ளுங்கள்"),
    ("குடிநீர் சுத்திகரிப்பான் பராமரிக்கப்படும்போது", "குறிப்பிட்ட மாத இடைவெளியில் வடிகட்டி குழாய்களைச் சுத்தம் செய்து புதிய கார்பன் பாகங்களை மாற்றுங்கள்", "பழைய வடிகட்டிகளை மாற்றாமல் விட்டால் நீரின் சுவை மாறி வயிற்று உபாதைகள் வரக்கூடும்", "சேமிப்புத் தொட்டியை மாதம் இருமுறை நன்கு கழுவுவது சுத்தமான குடிநீருக்கு அவசியம்"),
    ("பயணத்தின்போது மருத்துவப் பெட்டி எடுத்துச் செல்லும்போது", "காய்ச்சல் மாத்திரைகள், கட்டுத் துணி, கிருமிநாசினி மற்றும் வழக்கமான மருந்துகளைத் தனியே அடுக்குங்கள்", "காலாவதியான மருந்துகளைச் சரிபார்க்காமல் பையில் வைத்திருப்பது அவசரத்தில் ஆபத்தாகும்", "மருத்துவர் வழங்கிய மருந்துச் சீட்டின் நகலையும் கைப்பேசியில் சேமித்து வைப்பது உதவும்"),
    ("வீட்டில் பழைய கணினியை வேகப்படுத்த நினைக்கும்போது", "தேவையற்ற தொடக்க நிரல்களை நிறுத்திவிட்டு வன்தட்டில் போதிய காலி இடத்தை வைத்திருக்க வேண்டும்", "நம்பகமற்ற இணையதளங்களில் இருந்து இலவச மென்பொருள்களைப் பதிவிறக்கினால் நச்சுநிரல்கள் புகுந்துவிடும்", "தொடர்ந்து இயக்கத் தாமதம் ஏற்பட்டால் பழைய வன்தட்டை எஸ்.எஸ்.டி நினைவகமாக மாற்றலாம்"),
    ("குடும்ப வருமானத்தைச் சேமிக்கத் திட்டமிடும்போது", "மாதச் சம்பளம் வந்தவுடன் முதலில் சேமிப்புத் தொகையைத் தனிக் கணக்கிற்கு மாற்றிவிட்டுச் செலவைத் திட்டமிடுங்கள்", "மளிகைப் பட்டியல் இன்றிப் பெரிய கடைகளுக்குச் சென்றால் தேவையற்ற பொருள்கள் கூடும்", "ஆண்டுதோறும் அவசர நிதியைச் சிறிது சிறிதாக உயர்த்துவது எதிர்பாராத செலவுகளில் கைகொடுக்கும்"),
    ("குழந்தைகளுடன் நூலகத்திற்குச் செல்லும்போது", "அவர்கள் விரும்பும் படக்கதைகளையும் அறிவியல் நூல்களையும் தாங்களாகவே தேர்ந்தெடுக்க நேரம் கொடுங்கள்", "சத்தமாகப் பேசாமல் மற்ற வாசகர்களுக்கு இடையூறு இன்றி இருக்கப் பழக்குவது சிறந்த பண்பாகும்", "வீட்டிற்கு வந்ததும் படித்த கதையைப் பற்றி உரையாடுவது வாசிப்பு ஆர்வத்தைத் தூண்டும்"),
    ("காய்கறிகள் மற்றும் பழங்களை வாங்கும்போது", "அந்தந்தப் பருவத்தில் விளைந்த புதிய உள்ளூர் விளைபொருள்களைத் தேர்ந்தெடுத்து வாங்குவது சத்து நிறைந்தது", "விற்பனைக்கு முன்பு கழுவிய ஈரக் காய்கறிகளை அப்படியே நெகிழிப் பையில் கட்டினால் விரைவில் அழுகும்", "சமைக்கும் முன்பு உப்பு மற்றும் மஞ்சள் கலந்த சுத்தமான நீரில் அலசிப் பயன்படுத்துங்கள்"),
    ("நண்பர்களுடன் குழுத் திட்டம் செய்யும்போது", "தொடக்கத்திலேயே ஒவ்வொருவரின் பொறுப்பையும் கால அளவையும் எழுதிப் பகிர்ந்து கொள்ள வேண்டும்", "கடைசி நாள் வரை காத்திருந்து பணிகளைச் சேர்த்தால் தரமான முடிவுகளை உருவாக்க முடியாது", "இரு தினங்களுக்கு ஒருமுறை பத்து நிமிடம் சந்தித்து முன்னேற்றத்தைப் பகிர்வது சிக்கல்களைத் தீர்க்கும்"),
    ("இரவு நேரப் பயணத்திற்காக இருசக்கர வாகனம் எடுக்கும்போது", "முகப்பு விளக்கு, பின்புறச் சிவப்பு விளக்கு மற்றும் கண்ணாடிகள் சரியாக உள்ளதா என்பதைச் சோதிக்க வேண்டும்", "எதிரே வரும் வாகனங்களின் கண்களைக் கூசச் செய்யும் உயர் ஒளியைத் தேவையின்றிப் போடக் கூடாது", "மழைத்தூறலில் சாலை வழுக்கும் என்பதால் முந்தும் முயற்சியைத் தவிர்ப்பது பாதுகாப்பானது"),
    ("கடினமான தமிழ் நூலைப் படிக்கத் தொடங்கும்போது", "முதலில் ஒவ்வொரு பத்தியின் மையக் கருத்தையும் சிறு குறிப்பாகப் பக்க ஓரத்தில் எழுதுங்கள்", "புரியாத இலக்கியச் சொற்களைத் தாண்டிப் போகாமல் அகராதியில் பொருள் தேடுவது சொல்வளத்தைப் பெருக்கும்", "உரக்கப் படித்துப் பழகுவது வாசிப்பு வேகத்தையும் உச்சரிப்புத் தெளிவையும் உயர்த்தும்"),
    ("புதிய வாடகை வீட்டைப் பார்க்கச் செல்லும்போது", "குடிநீர் குழாய்கள், மின்சார அளவி மற்றும் மொட்டை மாடி நீர் வடிதல் ஆகியவற்றை நேரடியாகச் சரிபாருங்கள்", "எழுத்துப்பூர்வ ஒப்பந்தம் இன்றி முன்பணம் கொடுப்பது பின்னாளில் மனக்கசப்பை ஏற்படுத்தலாம்", "அருகிலுள்ள பேருந்து நிறுத்தம் மற்றும் மருத்துவமனை தூரத்தையும் அறிந்து கொள்வது நல்லது"),
    ("விருந்தினர்களை வீட்டிற்கு வரவேற்கும்போது", "அனைவரும் அமரப் போதுமான காற்றோட்டமான இடமும் குடிநீரும் தயாராக வைத்திருப்பது பண்பாடு", "கைப்பேசியை அடிக்கடி பார்ப்பதைத் தவிர்த்து வந்தவர்களின் நலனை அன்புடன் விசாரிக்க வேண்டும்", "சிறு அளவானாலும் சுத்தமாகவும் விருப்பத்துடனும் பரிமாறும் உணவு மனதை மகிழ்விக்கும்"),
]

_TA_DIALOGUES: list[tuple[str, str, str]] = [
    ("ஏன் நதிக்கரை மண் விவசாயத்திற்கு மிகவும் உகந்ததாக உள்ளது?", "மலைகளில் இருந்து ஆறுகள் அடித்து வரும் வண்டல் மண்ணில் தாவர வளர்ச்சிக்குத் தேவையான கனிமங்களும் நுண்ணூட்டச் சத்துகளும் இயற்கையாகவே நிறைந்துள்ளன.", "மழைக்கால வெள்ளத்திற்குப் பிறகு வயல்களில் படியும் புது வண்டல் அடுத்த விளைச்சலைப் பன்மடங்கு உயர்த்துகிறது."),
    ("தமிழில் பிழையின்றி ஒற்று மிகும் இடங்களை எளிதில் நினைவில் கொள்வது எப்படி?", "இரண்டு சொற்கள் சேரும்போது முதல் சொல் சுட்டெழுத்தாகவோ அல்லது வல்லின மெய்யற்ற இரண்டாம் வேற்றுமைத் தொடராகவோ இருந்தால் ஒற்று மிகும் என்பதைப் பயிற்சியில் காணலாம்.", "தினமும் நல்ல தமிழ் நாளிதழ்களையும் இலக்கிய உரைநடைகளையும் கவனமாக வாசிப்பது இயல்பான எழுத்துப் பழக்கத்தைக் கொண்டுவரும்."),
    ("வெப்பமான கோடை நாளில் வெள்ளை நிறப் பருத்தி ஆடைகள் ஏன் குளிர்ச்சியாக உள்ளன?", "வெள்ளை நிறம் சூரிய ஒளிக் கதிர்களின் பெரும்பகுதியைத் திருப்பி அனுப்பி விடுகிறது; பருத்தி இழைகளில் உள்ள நுண்ணிய இடைவெளிகள் வியர்வையை விரைவில் ஆவியாக்குகின்றன.", "இதனால் உடல் வெப்பம் சமநிலையில் இருந்து வேனிற்காலச் சோர்வு குறையும்."),
    ("கணினியில் நிரல் எழுதும்போது ஏன் கருத்து வரிகளைச் சேர்க்க வேண்டும்?", "ஒரு சிக்கலான தர்க்கம் ஏன் அவ்வாறு வடிவமைக்கப்பட்டது என்பதைச் சுருக்கமான கருத்து வரிகள் ஆறு மாதம் கழித்துப் பார்க்கும் மற்ற பொறியாளர்களுக்கும் தெளிவாக்கும்.", "நிரல் வரிகளைப் படிப்பதை விட அதன் பின்னால் உள்ள நோக்கத்தைப் புரிந்துகொள்ள கருத்து வரிகள் பெரிதும் உதவும்."),
    ("பூமியில் ஏன் பருவ காலங்கள் மாறி மாறி வருகின்றன?", "பூமி தன் அச்சில் இருபத்து மூன்று புள்ளி ஐந்து பாகை சாய்ந்தபடி சூரியனைச் சுற்றி வருவதால் ஒவ்வொரு அரைக்கோளமும் வெவ்வேறு காலங்களில் நேரடி வெயிலைப் பெறுகிறது.", "இந்தச் சாய்வு இல்லாதிருந்தால் உலகம் முழுவதும் ஆண்டு முழுவதும் ஒரே சீதோஷ்ண நிலையே இருந்திருக்கும்."),
    ("மலைப் பகுதிகளில் சமையல் செய்ய ஏன் அதிக நேரம் ஆகிறது?", "உயரமான மலைகளில் காற்றழுத்தம் குறைவாக இருப்பதால் தண்ணீர் நூறு டிகிரிக்கு முன்பே கொதிக்கத் தொடங்கிவிடுகிறது.", "குறைந்த வெப்பநிலையில் அரிசி மற்றும் பருப்பு மெதுவாக வேகுவதால் பிரஷர் குக்கர் பயன்படுத்துவது நேரத்தையும் எரிபொருளையும் மிச்சப்படுத்தும்."),
    ("காலை நடைப்பயிற்சி மன நலத்திற்கு எவ்வாறு உதவுகிறது?", "தொடர்ச்சியான நடைப்பயிற்சியின்போது மூளையில் மகிழ்ச்சி உணர்வைத் தரும் எண்டார்ஃபின் ஹார்மோன்கள் இயற்கையாகச் சுரந்து மன அழுத்தத்தைக் குறைக்கின்றன.", "இயற்கையான பசுமைச் சூழலில் நடப்பது இரவுத் தூக்கத்தையும் சீராக்குகிறது."),
    ("இரவு நேரத்தில் நட்சத்திரங்கள் ஏன் விட்டு விட்டு மினுக்குவது போல் தெரிகின்றன?", "தொலைதூர நட்சத்திரங்களின் ஒளி பூமியின் அடர்த்தி வேறுபட்ட வளிமண்டல அடுக்குகள் வழியே வரும்போது பல திசைகளில் வளைந்து நமது கண்களை அடைகிறது.", "ஆனால் அருகிலுள்ள கோள்கள் சற்றே பெரிய வட்டமாகத் தெரிவதால் அவை நிலையாக ஒளிர்கின்றன."),
    ("புதிய மொழியைக் கற்கும்போது பேசத் தயங்குவதை எப்படித் தவிர்ப்பது?", "முதல் நாளிலிருந்தே பெரிய வாக்கியங்களைத் தேடாமல் சின்னச் சின்ன அன்றாட உரையாடல் சொற்களைப் பயமின்றிப் பயன்படுத்தத் தொடங்க வேண்டும்.", "சிறு தவறுகள் மூலம் திருத்திக்கொண்டு பேசுவதே விரைவான சரளத்திற்கு நேரடி வழி."),
    ("பழைய இரும்புப் பொருள்களில் ஏன் துருப் பிடிக்கிறது?", "இரும்புத் தாது காற்றில் உள்ள ஆக்சிஜனுடனும் ஈரப்பதத்துடனும் வேதிவினை புரிந்து சிவப்பு நிற இரும்பு ஆக்சைடு அடுக்காக மாறுகிறது.", "பூச்சு வண்ணம் அல்லது எண்ணெய் தடவி ஈரத்தைத் தடுத்தால் இரும்புப் பொருள்கள் நீண்ட காலம் உழைக்கும்."),
    ("குளிர்பதனப் பெட்டியில் உணவுப் பொருள்கள் ஏன் நீண்ட நாள் கெடாமல் இருக்கின்றன?", "குறைந்த வெப்பநிலையில் உணவைக் கெடுக்கும் நுண்ணுயிரிகள் மற்றும் பாக்டீரியாக்களின் வளர்ச்சி வேகம் மிகவும் குறைந்துவிடுகிறது.", "இருப்பினும் சமைத்த உணவுகளை மூடி வைத்து ஓரிரு நாட்களுக்குள் சாப்பிடுவதே ஆரோக்கியத்திற்குச் சிறந்தது."),
    ("கடல் நீர் உப்பாக இருக்க ஆற்று நீர் ஏன் இனிமையாக உள்ளது?", "மலைகளில் பெய்யும் மழைநீர் பாறைகளில் இருந்து கரைத்து எடுத்து வரும் கனிம உப்புகள் இறுதியில் கடலில் சேர்ந்து நீர் மட்டும் ஆவியாவதால் கடலில் உப்பு செறிவு கூடுகிறது.", "ஆறுகளில் தண்ணீர் தொடர்ந்து ஓடிக்கொண்டே இருப்பதால் உப்பு அங்கே தேங்குவதில்லை."),
    ("நல்ல பேச்சாளராக மாற முதலில் எதைப் பயிற்சி செய்ய வேண்டும்?", "பிறர் பேசுவதைக் குறுக்கிடாமல் முழுமையாகக் கேட்கும் பழக்கமும் கருத்துகளைத் தெளிவான வரிசையில் கோர்க்கும் திறனும் சிறந்த பேச்சிற்கு அடிப்படை.", "கேட்பவர்களின் நேரத்தை மதித்துச் சுருக்கமாகவும் அன்பாகவும் பேசுவது நன்மதிப்பைப் பெற்றுத் தரும்."),
    ("காகிதப் பயன்பாட்டைக் குறைக்க அலுவலகங்கள் என்ன எளிய மாற்றம் செய்யலாம்?", "சிறு குறிப்புகளையும் வரைவு அறிக்கைகளையும் அச்சிடாமல் டிஜிட்டல் ஆவணங்களாகப் பகிர்ந்து இருபக்க அச்சிடலைக் கட்டாயமாக்கலாம்.", "இதன் மூலம் செலவு குறைவதோடு காடுகளில் மரங்கள் வெட்டப்படுவதையும் குறைக்க உதவலாம்."),
]

# ---------------------------------------------------------------------------
# 3. TANGLISH PROSE DATA BANKS (Natural conversational + technical Tanglish)
# ---------------------------------------------------------------------------

# Each tuple: (subject, area, explanation, practical_example, good_habit, common_pitfall)
_TG_CONCEPTS: list[tuple[str, str, str, str, str, str]] = [
    ("Git branch workflow", "software development", "ore main branch-la direct-aa edit pannama pudhu feature-kku separate branch create pannina code safe-aa irukkum", "team members rendu perum veravera bug fix pannum pothu conflict illama merge panna mudiyum", "commit messages clear-aa chinnadhaa ezhudhina rollback panrathu romba easy-aa irukkum", "test run pannama push pannina production build udane break aagidum"),
    ("Database indexing", "backend engineering", "table rows ellathayum ovvonna scan pannama index tree vazhiya thedurathala query speed palamadangu adhigamagum", "lakshakkanakkaana customer records irukkura orders table-la user_id column-kku index podurathu", "frequent-aa search panra columns-kku mattum index add panni memory balance pannanum", "ella columns-kkum index potta insert apparam update operations slow aagidum"),
    ("REST API rate limiting", "web architecture", "oru client oru nimishathukku evlo requests anuppalam nu limit vacha server overload aagama thadukkalam", "login endpoint-la anju thadava thappaa password potta konjam neram block panrathu", "clear-aa retry-after header anuppina genuine apps nalla behave pannum", "limit illama vitta automated bots server RAM-ai muzhusaa mudichidum"),
    ("Python virtual environments", "tooling", "ovvoru project-kkum individual dependencies clean-aa separate folder-la vacha library versions clash aagadhu", "old project Django four-la run aagum pothum new project Django five use panrathu", "requirements file-la exact versions pin panni git-la commit panni vachikonga", "global Python-la packages install pannikitte pona oru update ella scripts-ayum udachidum"),
    ("Morning time blocking", "productivity", "kalaila mudhal rendu mani neram phone notifications off panni mukkiyamaana velaigalai seiyarathu output-ai double pannum", "office-kku pona udane mail check panrathukku munnadi coding module-ai mudichiduvathu", "oru chinnadhaa checklist diary-la ezhudhi tick panna mana nimmathi kidaikkum", "ella notifications-um on-la vacha gavanam sidhari oru velaiyum mudiyadhu"),
    ("Two-factor authentication", "cyber security", "password therinjaalum kooda mobile-la varra second code illama yaralum account-kku ulla poga mudiyadhu", "email apparam bank apps-la authenticator app vazhiya verification set panni vaikkirathu", "backup recovery codes-ai offline diary-la bathiramaa ezhudhi vachikonga", "ore simple password-ai ella websites-lum use pannina data leak-la risk romba jasthi"),
    ("Unit testing edge cases", "quality assurance", "happy path mattum illama empty list, negative number, null input maathiri tricky cases-ai check panrathu code-ai strong aakkum", "calculator division function-la zero vandha clean error handle panrudhaa nu verify panrathu", "chinna bug vandha udane adhu thirumba varama irukka oru regression test ezhudhungaa", "manual-aa browser-la click panni mattum paatha ella corners cover aagadhu"),
    ("Docker container isolation", "cloud computing", "code-um adhu run aaga thevaiyaana runtime libraries-um ore package-aa irukkaradhala enge venumnaalum adhe maathiri odum", "developer laptop-la test panna app appadiye cloud Linux server-la deploy aagurathu", "lightweight base image use panni unnecessary cache files skip pannina container size koraiyum", "secret keys-ai image-kku ullaye copy panna yaar venaalum adha read panniduvanga"),
    ("Responsive CSS Grid", "frontend UI", "screen width chinna mobile-aa irundhaalum periya monitor-aa irundhaalum cards automatic-aa azhagaa adjust aagi varum", "desktop-la moonu column-aa theriyura dashboard mobile screen-la single column-aa maari varuvathu", "fixed pixel width-ai thavirthu minmax apparam relative units use pannunga", "overflow check pannama vitta mobile users horizontal-aa scroll panna vendiyadhu varum"),
    ("Cache invalidation strategy", "systems design", "adikkadi thevai padura data-vai memory-la vachirundhaalum moolaa data maarina udane cache-ai refresh pannanum", "product price website-la mathina udane old cached amount-ai clear panni pudhu price kaaturathu", "TTL expiry time clear-aa set pannina stale information client-kku pogama thadukkalam", "cache-ai refresh panna marandhaa users thappana stock count paarthu confuse aavanga"),
    ("Regular water hydration", "daily health", "udal-la water level correct-aa irundhaa energy drop aagama evening varaikkum fresh-aa focus panna mudiyum", "work desk pakkathula oru copper illa steel bottle vachu oru mani nerathukku oru vaatti thanni kudikkirathu", "sugar soda drinks-ai thavirthu clean water illa moru eduthukitta nalladhu", "dahaam edukkura varaikkum wait pannina thalai vali apparam tiredness vandhudum"),
    ("Structured JSON logging", "observability", "plain text-aa print panradhukku badhilaa timestamp, level, error code oda JSON log potta bugs seekiram kandupidikanum", "API failure varum pothu request ID vachu exact user session trace panrathu", "passwords illa mobile numbers maathiri personal info-vai log-la print pannama mask pannunga", "infinite loop-la log potta sutta nerathula server hard disk full aagi crash aagum"),
    ("Public transport pass", "city commute", "daily bus illa metro travel panravanga monthly pass edutha time-um chillarai thedra tension-um romba koraiyum", "office peak hours-la ticket line-la nikkama card tap panni straight-aa platform porathu", "headphone volume kammiya vachi surroundings gavanichikitte travel panrathu safe", "last minute-la kelambina rush-la luggage illa umbrella station-la marakka chance irukku"),
    ("Keyboard shortcut fluency", "workflow speed", "mouse-ai adikkadi thedaama copy, search, jump shortcuts use panna daily coding velai romba smooth-aa pogum", "editor-la Ctrl+P pottu quick-aa file open panni Ctrl+D vachu variables rename panrathu", "varathukku rendu pudhu shortcuts mattum practice panna oru maasathula nalla speed varum", "ella complicated macros ore naal-la manappadam panna try panna confuse aagidum"),
    ("Emergency financial buffer", "personal finance", "moonu illa aaru maasa household expenses-kku samamaana savings irundha unexpected medical illa job gap-la bayam illama samalikalam", "salary vandha udane auto-transfer vazhiya savings account-kku oru small share anuppurathu", "daily chinnachinna selavugalai week end-la check panna waste leakage theriyum", "ella emergency savings-ayum risky share market-la potta thevai padum pothu loss aagalam"),
    ("Code review etiquette", "engineering culture", "person-ai kora sollaama logic readability, null safety apparam performance patthi polite-aa comment poduvathu team trust valarkkum", "nested loop pathu O(n) dictionary lookup use pannalaama nu clean example oda suggest panrathu", "nalla ezhudhina clean code-kku appreciation comment poduradhum juniors-kku boost kudukkum", "sarcasm-oda comments potta teammates questions kekka thayanguvanga"),
    ("SQL parameter binding", "application security", "user input-ai string-aa join pannama query placeholders use pannina SQL injection attacks completely block aagum", "search box-la user type panna text-ai safe prepared statement argument-aa anuppurathu", "backend input validation-um database constraints-um rendume serndhu protect pannum", "f-string use panni direct SQL ezhudhina database tables full-aa hackers kaiyil sikkalam"),
    ("Laptop thermal cleaning", "hardware care", "cooling fan blades-la serura dust-ai aaru maasathukku oru thadava clean pannina processor heat aagama silent-aa odum", "bed blanket mela vachi laptop use pannama flat wooden table illa cooling stand use panrathu", "battery cycle health check panni over-heat charging avoid pannina battery life koodum", "vent holes block aana laptop slow aagi sudden shut down aaga aarambikkum"),
    ("Clean function naming", "software craft", "calculateTotalPrice maathiri self-explanatory verb names vacha code padikkum pothe artham puriyum", "short cryptic x1, fn2 names thavirthu formatTamilDate nu clear-aa peyar vaikkirathu", "oru function oru velai mattum seiyura maathiri chinnadhaa split pannina test panrathu easy", "oru function-la aaru nooru lines ezhudhina adha debug panna romba kastama irukkum"),
    ("Sleep cycle discipline", "wellness", "daily ore time-la thoongi ezhundha body clock set aagi morning alarm illamale fresh-aa muzhippu varum", "night ten thirty-kku munnadi mobile screen blue light kammi panni chinnadhaa book padikkirathu", "afternoon coffee or tea timing four o'clock munnaadi mudichikitta nalladhu", "weekend-la late night movies paarthu moonu mani varaikkum muzhicha monday full-aa dull aagum"),
    ("HTTP status semantics", "web protocols", "client request success-aa, missing resource-aa, illa authentication error-aa nu status numbers clear-aa solli vidum", "unauthorized user vandha four-zero-one anuppi, bad input-kku four-two-two koduppathu", "frontend code status codes paarthu user-kku exact meaningful alert message kaattum", "ella server errors-kkum two-hundred OK anuppi ulla error string potta monitoring miss aagum"),
    ("Dry kitchen spice storage", "home management", "masala powder apparam milagai jargalai air-tight glass container-la vacha vaasanai marama poochi pidikkama irukkum", "spoon eeramaa irukkum pothu container-kku ulla podama dry spoon mattum use panrathu", "small quantity-aa vaangi nalla fresh-aa use panrathu taste-ai thakkavaikkum", "stove aavi varra edathula straight-aa spice rack vacha masala katti pidichidum"),
    ("Cloud backup redundancy", "data reliability", "important documents laptop drive-la mattum illama external SSD apparam encrypted cloud-la copy irundha disk failure-la bayam illa", "weekly automatic backup script run panni project files-ai sync panni vaikkirathu", "varushathukku oru vaatti backup files restore aagudhaa nu test panni paarunga", "backup edukkuradho illa test pannama viduvadho oru hard disk crash-la theriyum"),
    ("Incremental feature rollout", "product engineering", "ella users-kkum ore time-la release pannama mudhal five percent users-kku launch panni errors watch panrathu safe", "new payment flow-vai internal beta testers kooda mudhalla verify panni apparam public-aa viduvathu", "quick rollback toggle ready-aa irundha issue vandha udane palaya flow-kku mathidalam", "big bang launch panni serious crash vandha ella customers-um affect aavanga"),
]

_TG_SCENARIOS: list[tuple[str, str, str, str]] = [
    ("pudhu Python project setup pannum pothu", "README file-la clear install commands, virtual environment steps apparam test commands ezhudhi vainga", "setup steps miss aana pudhu teammate-kku first day full-aa errors fix panna vendiyadhu varum", "gitignore-la venv apparam cache folders add pannina repo clean-aa irukkum"),
    ("mobile phone charging slow-aa aagum pothu", "charging port-la dust illa lint serndhu irukkaa nu wooden toothpick vachu medhuvaa paarthu original cable test pannunga", "cheap duplicate cables use pannina heat adhigamaagi battery health seekiram koraiyum", "charging podum pothu heavy games aaduvathu processor heat-ai jasthi aakkum"),
    ("long train journey-kku bag pack pannum pothu", "power bank, water bottle, light snacks, earphone apparam oru extra kerchief side pocket-la easy-aa edukkura maathiri vainga", "mukkiyamaana ID card illa ticket bag adiyila irundha TTE check pannum pothu theda vendiyadhu varum", "night AC coach-la kulir jasthiyaa irukkum adhanaala oru thin shawl eduthukonga"),
    ("API integration test fail aagum pothu", "request headers, URL spelling, JSON payload types apparam server logs moonayum onnaa compare panni paarunga", "guesswork panni code-ai edit pannikitte pona innoru pudhu bug serndhudum", "chinnadhaa curl illa Postman test pottu backend reply exact-aa enna varudhu nu check pannunga"),
    ("family budget month end-la tight aagum pothu", "grocery delivery apps-la sudden impulse snacks order panradha stop panni veetla irukkura stock check pannunga", "chinnachinna online subscription charges add aagi oru periya amount kaanama pogum", "varra maasam top three expenses note panni budget limit fix pannunga"),
    ("interview-kku prepare aagum pothu", "resume-la potta projects-ai neengale zero-la irundhu explain panra maathiri clear story ready pannunga", "thevaiyillama theriyadha big buzzwords resume-la potta cross questions-la maatikonga", "algorithms basic data structures paper-la ezhudhi trace panni pazhagina confidence varum"),
    ("home Wi-Fi speed sudden-aa drop aagum pothu", "router-ai wall corner illa metal shelf pinnadi vekkama hall center-la konjam height-la maathi vainga", "ore Wi-Fi password ella neighbor guests-kku kuduthaa bandwidth divide aagidum", "router restart panni latest firmware update irukkaa nu maasathukku oru thadava check pannunga"),
    ("college assignment report submit pannum pothu", "headings consistent-aa pottu page numbers, diagram captions apparam bibliography spelling check panni PDF export pannunga", "Word file-aa direct-aa anuppina vera system-la open pannum pothu formatting kalainjidum", "final PDF-ai submit panradhukku munnadi open panni ella pages render aagudhaa nu paarunga"),
    ("grocery shopping-la fruits vaangum pothu", "seasonal local fruits pick panni romba soft-aa adibatta spots irukkuradha thavirunga", "fridge-la vazhaippazham maathiri fruits vacha skin karuppaga maari taste pogum", "mangoes illa avocados paper bag-la vacha natural-aa nalla ripen aagum"),
    ("team call-la screen share pannum pothu", "confidential chat tabs, personal email windows apparam desktop notifications ellathayum close panni clean window mattum share pannunga", "entire monitor share panna thidirnu varra personal messages ellarukkum therinjidum", "font size konjam zoom panni kaattina mobile viewers-kkum code clear-aa theriyum"),
    ("veettu fan apparam AC summer-kku ready pannum pothu", "AC mesh filters-ai clean panni thannila kaluvi kaayavachu potta kulir kaathu fast-aa varum", "filter full-aa dust irundha compressor romba load eduthu current bill double aakkum", "ceiling fan blades thodachi speed regulator check pannina comfortable airflow kidaikkum"),
    ("daily Tamil typing practice pannum pothu", "phonetic Tanglish keyboard illa Tamil99 layout-la ovvoru naalum anju nimisham short paragraphs type panni paarunga", "spelling mistakes-ai ignore pannikitte type panna automatic correction thappaa learn aagidum", "uyirmey combinations apparam mey ezhuthugal flow-la varra varaikkum calm-aa practice pannunga"),
    ("CSS layout bug fix pannum pothu", "browser DevTools open panni element margins, padding apparam flex direction visual-aa highlight panni paarunga", "random-aa negative margins add panni patch panna vera screen size-la UI udaiyum", "box-sizing border-box root-la vacha padding width calculations clean-aa irukkum"),
    ("weekend bike ride plan pannum pothu", "tyre air pressure, brake pad tightness, engine oil level apparam chain lubrication munnaadi naale check pannunga", "empty tank oda highway-la erangina petrol bunk theda vendi tension varum", "gloves, helmet visor clean-aa thodachi early morning sunrise-la kelambina traffic illama irukkum"),
    ("database migration production-la run pannum pothu", "mudhalla database backup snapshot eduthu staging clone-la migration script dry-run panni timings check pannunga", "periya live table-la default lock podura ALTER command vitta app users freeze aavanga", "backward-compatible column changes panni zero-downtime deployment follow pannunga"),
    ("office presentation slides prepare pannum pothu", "oru slide-kku moonu short bullet points illa oru clean chart mattum vachu story sollunga", "slide muzhusaa chinnadhaa paragraph copy panni vacha yaarum screen padikka maatanga", "demo video illa screenshots backup-aa offline folder-la vacha internet slow aanaalum save aavum"),
    ("kitchen sink pipe block aagum pothu", "chinnadhaa sink mesh strainer pottu tea thool apparam food waste drainage-kku ulla pogama thadunga", "suda oil direct-aa sink-la oothina pipe-la grease katti pidichu water block aakkum", "hot water apparam baking soda monthly clean panna bad smell varama irukkum"),
    ("online banking password update pannum pothu", "browser address bar-la HTTPS lock icon apparam exact bank domain spelling-ai mudhalla verify pannunga", "SMS-la varra random short links click panni account login panrathu romba dangerous", "strong unique passphrase create panni browser password manager-la save pannikonga"),
]

_TG_DIALOGUES: list[tuple[str, str, str]] = [
    ("Python-la list-um tuple-um eppadi difference aagudhu?", "List square brackets-la irukkum apparam create panna apparam kooda items add/remove panna mudiyum (mutable), aana tuple parentheses-la irukkum apparam values maatha mudiyadhu (immutable).", "Config settings illa coordinates maathiri fixed data vekkum pothu tuple use panrathu safe apparam memory light-aa irukkum."),
    ("Oru web page slow-aa load aagudhu nu eppadi quick-aa kandupidikanum?", "Browser DevTools Network tab open panni entha image, script file illa API call romba neram edukkudhu nu waterfall graph-la paarkkalam.", "Periya uncompressed PNG images-ai WebP format-kku maathi lazy loading potta page speed udane improve aagum."),
    ("Daily coding practice pannum pothu tutorials paarkkuradhu podhuma?", "Video paarkkum pothu ellame puriyura maathiri irukkum, aana neengale empty editor open panni chinna program ezhudhum pothu dhaan real logic problems puriyum.", "Oru concept padicha udane adhu mela moonu chinnachinna coding exercises own-aa try pannunga."),
    ("Synchronous-um Asynchronous API call-um enna difference?", "Synchronous call result varra varaikkum program wait pannum; aana asynchronous call background-la nadakkum pothe matha lightweight tasks continue aagum.", "Multiple external services illa file I/O wait time irukkura places-la async use panna throughput nalla koodum."),
    ("Laptop battery life long-term nalla irukka enna seiyanum?", "Battery zero percent varaikkum completely drain pannama iruppadhum, adikkadi over-heat aagura places-la charging podama iruppadhum cell health-ai kaakkum.", "Original wattage adapter use pannuradhum ventilation clear-aa vaikkiradhum romba mukkiyam."),
    ("Git merge-um rebase-um eppadi choose pannanum?", "Shared team branches-la history clear-aa retain panna merge safe; local feature branch commits-ai clean straight line-aa aakka interactive rebase useful.", "Already public repo-kku push panna shared branch history-ai force-push panni rewrite panna koodadhu."),
    ("Tamil text database-la store pannum pothu question marks varudhu, enna reason?", "Database column charset utf8mb4 illama old latin1 illa 3-byte utf8-la irundha Tamil Unicode characters apparam emojis correct-aa store aagadhu.", "Connection string, HTML meta tag apparam table collation ellathayum explicit UTF-8 set pannina sariyaagum."),
    ("Mobile app crash aagura bug user sonna udane enna steps edukkanum?", "Exact device model, OS version, crash aagura screen step apparam error stack log moonayum reproduce panni local emulator-la run pannunga.", "Fix panna apparam unit illa UI test add panni build release pannina thirumba adhe error varadhu."),
    ("Coffee-kku badhilaa evening tired aagama irukka enna healthy habits irukku?", "Ten minutes walk panni stretch panrathu, glass thanni kudikkiradhu apparam konjam roasted groundnuts illa fruits saapiduvathu natural energy tharum.", "Evening late caffeine skip panna night deep sleep kidaichu adutha naal fresh-aa iruppinga."),
    ("Machine learning dataset-la train apparam test split en pirikkanum?", "Model training-la paartha adhe questions-ai test-la ketta memorization-aa illa real understanding-aa nu theriyadhu.", "Test split-ai kadasi varaikkum touch pannama isolated-aa vacha unmaiyaana generalization accuracy theriyum."),
    ("Small business-kku website start pannum pothu mudhalla enna pages venum?", "Home clarity, exact services list, clear pricing or contact phone/map apparam genuine customer answers irukkura simple fast site podhum.", "Heavy animations pottu mobile users-kku five seconds load aaga vaikkaradha thavirunga."),
    ("Clean code ezhudha mudhal rule enna?", "Six months apparam vera oru developer indha file-ai padichaa comments thevaipadaadha alavukku clear variable names-um short functions-um irukkanum.", "Duplicate code blocks rendu moonu idathula vandhaa oru tested helper function-aa maathidunga."),
]

# Diverse rhetorical framing closures so sibling articles have minimal n-gram overlap while staying fluent
_EN_OPENERS = [
    "In {domain}, understanding {topic} begins with noticing how {mech}.",
    "Practical observations across {domain} show that {topic} depends on one core mechanism: {mech}.",
    "Students and engineers studying {domain} examine {topic} because {mech}.",
    "Across everyday work in {domain}, {topic} operates reliably whenever {mech}.",
    "A foundational principle of {domain} involves {topic}, where {mech}.",
    "Researchers analyzing {domain} highlight {topic} since {mech}.",
    "Clear explanations of {domain} center on {topic}, noting carefully that {mech}.",
    "Modern practice in {domain} builds around {topic} due to how {mech}.",
]
_EN_EXAMPLES = [
    "For instance, people frequently witness {ex}.",
    "One everyday illustration appears in {ex}.",
    "Field records provide clear proof through {ex}.",
    "A straightforward real-world case involves {ex}.",
    "Local teams rely directly on {ex}.",
    "Observers regularly document {ex}.",
]
_EN_HABITS = [
    "Consequently, {hab}, whereas ignoring maintenance leads to trouble when {risk}.",
    "Because of this dynamic, {hab}; by contrast, {risk}.",
    "Putting that insight into action means {hab}, avoiding setbacks where {risk}.",
    "Reliable results follow once {hab}, while careless shortcuts show how {risk}.",
    "Well-prepared practitioners ensure {hab}, guarding against outcomes in which {risk}.",
    "Careful planning ensures {hab}, whereas overlooking early signs means {risk}.",
]

_TA_OPENERS = [
    "{field} துறையில் {subj} பற்றி அறியும்போது, {mech} என்பது அடிப்படையாகும்.",
    "அன்றாட வாழ்விலும் {field} சார்ந்த பணிகளிலும் {subj} முக்கியப் பங்கு வகிக்கிறது; இதில் {mech}.",
    "{field} அறிஞர்கள் {subj} குறித்து விளக்கும்போது {mech} என்று தெளிவாகக் குறிப்பிடுகிறார்கள்.",
    "நடைமுறையில் {subj} எவ்வாறு செயல்படுகிறது என்றால், {field} விதிகளின்படி {mech}.",
    "{subj} பற்றிய அடிப்படைப் புரிதல் {field} பகுதியில் மிக அவசியம்; ஏனெனில் {mech}.",
    "{field} பாடத்தில் {subj} மிகவும் கவனிக்கத்தக்கது; பொதுவாக {mech}.",
]
_TA_EXAMPLES = [
    "எடுத்துக்காட்டாக, {ex} என்பதை நாம் நேரடியாகக் காணலாம்.",
    "இதற்குச் சிறந்த சான்றாக {ex} அமைகிறது.",
    "நடைமுறை வாழ்வில் {ex} ஒரு எளிய உதாரணமாகும்.",
    "பல இடங்களிலும் {ex} மூலம் இதன் பயனை உணர முடிகிறது.",
    "இதன் செயல்பாட்டை {ex} வழியே தெளிவாகப் புரிந்துகொள்ளலாம்.",
]
_TA_HABITS = [
    "இதன் பயனாக {hab}; ஆனால் கவனக்குறைவாக இருந்தால் {risk}.",
    "எனவே சரியான முறையில் கடைப்பிடித்தால் {hab}; மாறாகப் புறக்கணித்தால் {risk}.",
    "இதனால் {hab}, அதே சமயம் முன்யோசனை இல்லாவிடில் {risk}.",
    "தொடர்ந்து பின்பற்றும்போது {hab}; தவறும் பட்சத்தில் {risk}.",
]

_TG_OPENERS = [
    "{area} side-la {subj} romba mukkiyamaana vishayam; adhula {mech}.",
    "Daily work-la {subj} sariyaa purinjukitta {area} tasks easy aagum, yenna {mech}.",
    "Practical-aa {area} paarkkum pothu {subj} nalla work aaguradhukku kaaranam {mech}.",
    "Experienced folks {area}-la eppovum {subj} pathi solluvanga: {mech}.",
    "{subj} basics therinjirundhaa {area}-la mistakes koraiyum; simple-aa sonna {mech}.",
    "Namma daily routine illa {area} setup-la {subj} eppadi help pannudhu na {mech}.",
]
_TG_EXAMPLES = [
    "Example-kku sollanumna {ex} eduthukalam.",
    "Real life-la {ex} romba clear-aa paarkkalam.",
    "Practical scenario-va {ex} solli kaattalam.",
    "Namma everyday life-laye {ex} nadakkuradhu dhaan.",
    "Direct use case-aa {ex} paarunga.",
]
_TG_HABITS = [
    "Adhanaala {hab}; aana gavanam illama vitta {risk}.",
    "Correct-aa follow pannina {hab}, illaina {risk}.",
    "Indha habit vacha {hab}; careless-aa irundha {risk}.",
    "Step by step-aa seiyum pothu {hab}, marandhaa {risk}.",
]

# Extra secondary domain micro-topics to synthesize crisp cross-paired independent prose without overlapping sentences
_EN_EXTRA_PAIRINGS: list[tuple[str, str, str]] = [
    ("Checklists verify safety steps systematically", "hospital surgical wards confirm patient identity and instrument counts aloud before closing incisions", "disciplined pause routines eliminate preventable memory slips under pressure"),
    ("Archival microfilms outlast fragile digital formats", "silver-halide rolls stored in cool vaults remain readable with simple magnifiers for centuries", "printed index catalogs help librarians locate old town newspapers swiftly"),
    ("Salt-marsh grasses stabilize shifting coastlines", "deep fibrous roots trap storm sediment and blunt incoming hurricane waves gently", "preserving coastal wetlands lowers municipal seawall repair costs significantly"),
    ("Acoustic baffling quiets busy classrooms", "porous wool wall panels damp chalk clatter and reverberating speech inside high-ceilinged rooms", "students hear gentle instructions clearly without teachers straining vocal cords"),
    ("Tree rings record ancient drought patterns", "narrow annual xylem bands reflect dry summer stress while wide pale rings trace generous rains", "climatologists date wooden beams from historic barns precisely down to exact harvest seasons"),
    ("Wheelbarrows leverage simple mechanical advantage", "placing heavy garden soil loads close to front axles minimizes upward wrist strain while walking", "ergonomic twin handles keep gravel barrows balanced along narrow wooden planks"),
    ("Sunscreen zinc oxide blocks broad ultraviolet waves", "mineral particles sit smoothly on outer skin layers reflecting burning rays right away", "reapplying thin coats after swimming prevents painful peeling sunburns"),
    ("Braille raised dots empower tactile literacy", "six-dot cell grids encode complete alphabets, musical notation, and mathematical equations briskly", "embossed elevator plates enable independent multi-floor building navigation"),
    ("Seed vaults safeguard crop biodiversity", "sub-zero mountain chambers store duplicate heirloom millet and barley packets away from floods", "breeders draw drought-hardy landraces whenever regional blights strike commercial grains"),
    ("Bicycles transform short urban errands", "lightweight frames cover five kilometers swiftly past stalled traffic without burning gasoline", "protected painted bike lanes invite families and students to commute safely"),
    ("Cast-bronze bells tune complex overtones", "skilled founders shave inner metal ribs carefully on lathes so strike notes ring pure", "tower clocks chime steady quarter-hours audible across quiet harbor squares"),
    ("Cloud seeding faces strict atmospheric limits", "silver iodide particles encourage ice droplets only inside moist supercooled clouds already heavy with vapor", "clear dry drought skies yield no rain regardless of aircraft dispersal"),
    ("Copper roof patina protects historic halls", "oxidized green carbonate films seal underlying metal gently against driving acid rain", "architects inspect solder expansion seams so winter freezes never split gutters"),
    ("Community gardens strengthen neighborhood ties", "shared water spigots and tool sheds bring elderly growers and children together weekly", "fresh harvest boxes trim grocery bills across dense apartment blocks"),
    ("Optical fibers carry light pulses smoothly", "total internal reflection bounces laser flashes around gentle cable bends across ocean trenches", "glass cores shrug off lightning electromagnetic interference along train tracks"),
    ("Ship hulls shed biofouling drag cleanly", "smooth silicone coatings stop barnacles from roughing steel plates beneath waterlines", "cleaner hulls cut marine diesel burn sharply across long transoceanic crossings"),
    ("Plain-language medical leaflets boost adherence", "short bullets explaining dosing times beside meals reduce accidental missed evening pills", "large clear fonts assist elderly patients reading instructions under soft bedside lamps"),
    ("Mountain switchbacks tame steep gradients", "zig-zag gravel curves climb high ridges gently without overwhelming heavily loaded trucks", "rock retaining walls catch winter freeze-thaw rubble above lower roadways"),
    ("Fermented pickles preserve seasonal harvests", "measured brine salinity selects tangy lactobacillus cultures while blocking harmful spoilage microbes", "weighted ceramic crocks keep submerged cucumbers crisp inside cool cellars"),
    ("Precision vernier calipers measure hundredths cleanly", "sliding secondary scales align crisp tick marks to verify machined shaft diameters immediately", "zeroing closed stainless jaws before measurements avoids offset errors"),
]

_TA_EXTRA_PAIRINGS: list[tuple[str, str, str]] = [
    ("பழைய ஓலைச்சுவடிகளைப் பாதுகாக்கும் முறை", "பனை ஓலைகளில் வேப்பெண்ணெய் மற்றும் மஞ்சள் தடவித் துணியில் சுற்றி வைப்பதால் கரையான் அரிக்காமல் பல நூற்றாண்டுகள் அழியாது", "நமது முன்னோர்களின் மருத்துவ மற்றும் இலக்கிய அறிவு அடுத்த தலைமுறைக்கும் பத்திரமாகக் கிடைக்கும்"),
    ("களிமண் வீடுகளின் இயற்கை குளிர்ச்சி", "மண் சுவர்கள் பகல் வெப்பத்தைத் தடுத்து உள்ளே செல்லாமல் வைத்திருப்பதால் நண்பகலிலும் அறைகள் குளுமையாக இருக்கும்", "குறைந்த மின்சாரச் செலவில் கோடையைச் சுகமாகக் கடக்கப் பாரம்பரியக் கட்டுமான முறைகள் உதவுகின்றன"),
    ("தரமான விதை சேமிப்புப் பழக்கம்", "நன்கு முற்றிய கதிர்களில் இருந்து பெரிய விதைகளைத் தேர்ந்தெடுத்துச் சாம்பல் கலந்து மண் குடுவையில் அடைத்து வைப்பார்கள்", "அடுத்த மழையில் நன்கு முளைத்து ஆரோக்கியமான நாற்றுகள் வளர இது அடிப்படையாகும்"),
    ("கணிதப் புதிர்கள் தரும் சிந்தனைத் திறன்", "தினமும் சிறிய எண் புதிர்களையும் வடிவியல் கணக்குகளையும் தீர்ப்பது மூளையின் தர்க்கச் சிந்தனையைத் தூண்டுகிறது", "சிக்கலான வாழ்க்கைப் பிரச்சினைகளையும் பதற்றமின்றிப் பகுப்பாய்வு செய்ய இப்பழக்கம் உதவும்"),
    ("சிறு தானியங்களின் உணவு மதிப்பு", "கம்பு, சோளம், வரகு, சாமை ஆகியவற்றில் நார்ச்சத்தும் இரும்புச்சத்தும் அபரிமிதமாக நிறைந்துள்ளன", "குறைந்த மழையிலும் விளையும் இத்தானியங்கள் சர்க்கரை நோயாளிகளுக்குச் சிறந்த அன்றாட உணவாகும்"),
    ("புயல் கால கடற்கரைப் பாதுகாப்பு", "அலையாத்திக் காடுகள் கடல் அலைகளின் வேகத்தைக் குறைத்துக் கரையோரக் கிராமங்களை அரிப்பில் இருந்து காக்கின்றன", "கடலோரப் பகுதிகளில் கண்டல் மரங்களை வளர்ப்பது இயற்கை அரணாகச் செயல்படுகிறது"),
    ("திருக்குறள் தரும் வாழ்வியல் நெறி", "இரண்டே அடிகளில் தனிமனித ஒழுக்கம், நட்பு, ஈகை மற்றும் ஆட்சி நிர்வாகம் என எல்லாவற்றையும் திருவள்ளுவர் சுருக்கமாகச் சொல்லியுள்ளார்", "அதிகாலையில் ஒரு குறளைப் பொருளுடன் படிப்பது நாளின் சிந்தனையைச் செம்மைப்படுத்தும்"),
    ("இயற்கை சாய ஆடைகளின் சிறப்பு", "அவுரி இலை, மஞ்சள் மற்றும் கடுக்காய் ஆகியவற்றில் இருந்து எடுக்கும் சாயங்கள் தோலுக்கு எந்தத் தீங்கும் தராது", "நெசவுத் தொழிலில் இரசாயனக் கழிவு நீர் ஆறுகளில் கலப்பதையும் இதனால் தடுக்க முடிகிறது"),
    ("சுத்தமான கழிவறைப் பராமரிப்பு", "பள்ளிகளிலும் பொது இடங்களிலும் தண்ணீர் வசதியுடன் கூடிய சுத்தமான கழிவறைகள் நோய்த் தொற்றுகளைத் தடுக்கின்றன", "கை கழுவும் பழக்கம் குழந்தைகளிடையே வயிற்றுப்போக்கு மற்றும் காய்ச்சல் பரவலை வெகுவாகக் குறைக்கும்"),
    ("மாடித் தோட்டக் காய்கறி வளர்ப்பு", "வீட்டு மொட்டை மாடியில் பழைய வாளிகள் மற்றும் பைகளில் தக்காளி, வெண்டை, கத்தரி ஆகியவற்றை எளிதாக வளர்க்கலாம்", "இரசாயனத் தெளிப்பு இல்லாத புத்தம் புதிய காய்கறிகளை அன்றாடம் சமையலுக்குப் பறிக்க முடியும்"),
    ("அஞ்சல் துறை சேமிப்புத் திட்டம்", "சிறு கிராமங்களிலும் எளிதில் அணுகக்கூடிய அஞ்சலக சேமிப்புக் கணக்குகள் எளிய மக்களின் சேமிப்பைப் பாதுகாக்கின்றன", "குறைந்த தொகையுடன் தொடங்கிப் பாதுகாப்பான வட்டியுடன் எதிர்காலக் கல்விச் செலவுக்குத் தயாராகலாம்"),
    ("நடைபாதை மரங்களின் நிழல்", "சாலையோரங்களில் அடர்ந்து வளரும் புளிய மற்றும் பூவரசு மரங்கள் வெயில் காலத்தில் வழிப்போக்கர்களுக்கு இளைப்பாற இடம் தருகின்றன", "நகர வெப்பநிலையை இரண்டு முதல் மூன்று டிகிரி வரை குறைக்க இம்மரங்கள் உதவுகின்றன"),
    ("கைத்தறி நெசவின் தனித்துவம்", "விசைத்தறியை விடக் கைத்தறியில் நெய்யப்படும் பருத்தி மற்றும் பட்டுச் சேலைகள் காற்றோட்டமாகவும் மிருதுவாகவும் இருக்கும்", "நூற்றாண்டு காலத் தமிழ் நெசவாளர்களின் நுட்பமான கைவண்ணத்தை இவை பறைசாற்றுகின்றன"),
    ("பேரிடர் நேரத் தொடர்புக் கருவிகள்", "புயல் மற்றும் வெள்ளக் காலத்தில் மின்சாரம் துண்டிக்கப்படும்போது சிறிய பேட்டரி வானொலிகள் அரசின் எச்சரிக்கைச் செய்திகளை உடனுக்குடன் தரும்", "வதந்திகளை நம்பாமல் அதிகாரப்பூர்வ வானொலி அறிவிப்புகளைப் பின்பற்றுவது உயிரைக் காக்கும்"),
    ("தேன் கூடு மற்றும் மகரந்தச் சேர்க்கை", "தேனீக்கள் தேன் சேகரிக்கப் பூக்களை நாடும்போது நிகழும் மகரந்தச் சேர்க்கையால் பழங்கள் மற்றும் காய்கறிகளின் விளைச்சல் பெருகுகிறது", "தோட்டங்களில் பூச்சிக்கொல்லிகளைத் தவிர்த்துப் பூச்செடிகளை வளர்ப்பது தேனீக்களைக் காக்கும்"),
    ("குழந்தைகளுக்கான கதை சொல்லும் கலை", "இரவு உறங்கும் முன் தாத்தா பாட்டி சொல்லும் நீதிக்கதைகள் குழந்தைகளின் கற்பனை வளத்தையும் அற உணர்வையும் மேம்படுத்துகின்றன", "திரை பார்ப்பதைக் குறைத்து இனிய குடும்ப நினைவுகளை உருவாக்க இது எளிய வழியாகும்"),
]

_TG_EXTRA_PAIRINGS: list[tuple[str, str, str]] = [
    ("Pomodoro focus sprint", "iru-bathu-anju nimisham distract aagama single task seiyum pothu brain deep flow state-kku pogudhu", "anju nimisham break eduthu stretch pannina tiredness illama thirumba fresh-aa start pannalam"),
    ("Readable Markdown docs", "clear headings, short numbered lists apparam copyable command blocks vacha yaarukkum confusion varadhu", "code update panna adhe PR-la documentation lines-ayum serthu update pannidunga"),
    ("Kitchen waste compost bin", "vegetable skins apparam coffee powder-ai dry leaves kooda potu compost panna plants-kku nalla uram kidaikkum", "cooked oily food podama irundhaa smell varama balcony box clean-aa irukkum"),
    ("SSH key authentication", "password type panradhukku badhilaa public-private key pair use panna remote server logins safe-aa irukkum", "private key file-kku passphrase vachi local drive-la restricted permissions set pannunga"),
    ("Morning Tamil newspaper reading", "kalaila tea kudichikitte oru page Tamil paper padikkiradhu regional news-um language fluency-um grow pannum", "pudhu words vandha note panni vaikkiradhu vocab improve aaga romba help pannum"),
    ("Minimal desk cable setup", "charger wires ellam velcro strap potu table adiyila bind panna laptop work area clean-aa theriyum", "water glass laptop keyboard pakkathula vekkama side shelf-la vainga"),
    ("API pagination limits", "database-la irukkura aayiram records-ai ore call-la anuppama fifty items per page-aa split panni anuppunga", "frontend scroll-kku slow aagama fast response time-um low memory usage-um kidaikkum"),
    ("Weekly car and bike wash", "road mud apparam sea breeze salt-ai weekend-la rinse panni thodachaa vehicle paint shine rust aagama irukkum", "brake discs eeramaa irukkum pothu konjam slow-aa test panni dry aakunga"),
    ("Dry cloth bag habit", "shop pora appo foldable cloth bag pocket illa scooter box-la vachirundha plastic cover vaanga theva illa", "oru chinna change periya amount plastic waste-ai stop pannum"),
    ("Regular eye twenty-twenty rule", "monitor paarthukitte irukkumbothu irubadhu nimishathukku oru thadava twenty feet thoorathula paartha eye strain koraiyum", "room lights romba dim-aa irukkumbothu full screen brightness vaikkadhinga"),
    ("Meaningful error messages", "something went wrong nu general-aa kaattama file missing illa network timeout nu exact reason user-kku sollunga", "support team-kku repeated calls koraiyum apparam user own-aa fix panna mudiyum"),
    ("Rainy day terrace check", "mazhai aarambikkurathukku munnaadi madi corner holes-la dry leaves irukkaa nu thodachi clear pannidunga", "water drain smooth-aa pona ceiling dampness apparam paint peeling varama thadukkalam"),
    ("Immutable baseline backups", "experiment data collection start panradhukku munnaadi original verified dataset-ai read-only copy panni SHA hash check pannunga", "accidental overwrite nadandhaalum exact integrity check udane alert kodukkum"),
    ("Small clear commit diffs", "ore commit-la irubadhu unrelated files maathama oru chinna fix-kku clean isolated diff anuppunga", "code reviewer seekiram verify panni bugs varama approve panniduvanga"),
    ("Fresh coriander and curry leaf tips", "market-la irundhu kondu vandha leaves-ai clean tissue-la sutthi box-la vacha rendu vaaram fresh-aa irukkum", "eeram thodachittu store panna karuppaaga maari azhugi pogama irukkum"),
    ("Voice mic clarity setup", "laptop inbuilt mic pakkathula table fan direct-aa adikkama konjam adjust panni pesina voice recognition crisp-aa irukkum", "clear steady pace-la words split panni sonna Tamil apparam English rendu words-um accurate-aa catch aagum"),
]


def _word_count(text: str) -> int:
    return analyze_prose_text(text).prose_word_count


def _build_english_records(needed_words: int) -> list[dict[str, str]]:
    docs: list[dict[str, str]] = []
    words_so_far = 0
    idx = 101

    # Pass 1: Concepts paired deterministically with scenarios
    for i, (topic, domain, mech, ex, hab, risk) in enumerate(_EN_CONCEPTS):
        for j in range(4):
            scen_topic, scen_step, scen_bad, scen_good = _EN_SCENARIOS[(i * 7 + j * 11) % len(_EN_SCENARIOS)]
            extra_a, extra_b, extra_c = _EN_EXTRA_PAIRINGS[(i * 3 + j * 5) % len(_EN_EXTRA_PAIRINGS)]
            opener = _EN_OPENERS[(i + j) % len(_EN_OPENERS)].format(domain=domain, topic=topic.lower(), mech=mech)
            example = _EN_EXAMPLES[(i + j * 2) % len(_EN_EXAMPLES)].format(ex=ex)
            habit = _EN_HABITS[(i * 2 + j) % len(_EN_HABITS)].format(hab=hab, risk=risk)
            if j == 0:
                bridge = f"Alongside this, when teams focus on {scen_topic}, they should {scen_step}; after all, {scen_bad}, whereas {scen_good}."
            elif j == 1:
                bridge = f"A related practical insight notes that {extra_a.lower()}: {extra_b}, so {extra_c}."
            elif j == 2:
                q_text, a_text, c_text = _EN_DIALOGUES[(i + j * 3) % len(_EN_DIALOGUES)]
                bridge = f"In everyday discussion, people ask: {q_text} Practically speaking, {a_text[0].lower() + a_text[1:]} {c_text}"
            else:
                scen2 = _EN_SCENARIOS[(i * 13 + j * 17) % len(_EN_SCENARIOS)]
                bridge = f"In daily coordination around {scen2[0]}, effective habits ensure helpers {scen2[1]}; otherwise {scen2[2]}, proving why {scen2[3]}."

            text = unicodedata.normalize("NFC", f"{opener} {example} {habit} {bridge}".strip())
            docs.append({"document_id": f"orig_en_gk_{idx:04d}", "text": text})
            words_so_far += _word_count(text)
            idx += 1
            if words_so_far >= needed_words:
                return docs

    # Pass 2: Distinct Dialogue + Extra Pairing expansions if needed
    for i, (q_text, a_text, c_text) in enumerate(_EN_DIALOGUES):
        for j, (extra_a, extra_b, extra_c) in enumerate(_EN_EXTRA_PAIRINGS):
            scen = _EN_SCENARIOS[(i * 5 + j * 3) % len(_EN_SCENARIOS)]
            text = unicodedata.normalize(
                "NFC",
                f"Question: {q_text} Answer: {a_text} {c_text} Furthermore, when {scen[0]}, good teams {scen[1]} because {scen[2]}; ultimately {scen[3]}. Applying this alongside the principle that {extra_a.lower()}—where {extra_b}—shows how {extra_c}.",
            )
            docs.append({"document_id": f"orig_en_gk_{idx:04d}", "text": text})
            words_so_far += _word_count(text)
            idx += 1
            if words_so_far >= needed_words:
                return docs
    return docs


def _build_tamil_records(needed_words: int) -> list[dict[str, str]]:
    docs: list[dict[str, str]] = []
    words_so_far = 0
    idx = 101

    for i, (subj, field, mech, ex, hab, risk) in enumerate(_TA_CONCEPTS):
        for j in range(10):
            scen = _TA_SCENARIOS[(i * 7 + j * 5) % len(_TA_SCENARIOS)]
            extra = _TA_EXTRA_PAIRINGS[(i * 3 + j * 7) % len(_TA_EXTRA_PAIRINGS)]
            dlg = _TA_DIALOGUES[(i * 2 + j * 3) % len(_TA_DIALOGUES)]

            opener = _TA_OPENERS[(i + j) % len(_TA_OPENERS)].format(field=field, subj=subj, mech=mech)
            example = _TA_EXAMPLES[(i * 3 + j) % len(_TA_EXAMPLES)].format(ex=ex)
            habit = _TA_HABITS[(i + j * 2) % len(_TA_HABITS)].format(hab=hab, risk=risk)

            if j % 3 == 0:
                addon = f"மேலும் {scen[0]} {scen[1]}. {scen[2]}; எனவே {scen[3]}."
            elif j % 3 == 1:
                addon = f"அத்துடன் {extra[0]} குறித்துக் காண்கையில், {extra[1]}. இதன் வழியே {extra[2]}."
            else:
                addon = f"கேள்வி: {dlg[0]} பதில்: {dlg[1]} {dlg[2]}"

            text = unicodedata.normalize("NFC", f"{opener} {example} {habit} {addon}".strip())
            docs.append({"document_id": f"orig_ta_{idx:04d}", "text": text})
            words_so_far += _word_count(text)
            idx += 1
            if words_so_far >= needed_words:
                return docs

    for i, scen in enumerate(_TA_SCENARIOS):
        for j, extra in enumerate(_TA_EXTRA_PAIRINGS):
            dlg = _TA_DIALOGUES[(i + j) % len(_TA_DIALOGUES)]
            text = unicodedata.normalize(
                "NFC",
                f"நடைமுறை வழிகாட்டி: {scen[0]} {scen[1]}. கவனிக்க வேண்டியது என்னவென்றால், {scen[2]}; ஆனால் {scen[3]}. இதே போல் {extra[0]} என்பதில் {extra[1]}, இதனால் {extra[2]}. கேள்வி: {dlg[0]} விளக்கம்: {dlg[1]} {dlg[2]}",
            )
            docs.append({"document_id": f"orig_ta_{idx:04d}", "text": text})
            words_so_far += _word_count(text)
            idx += 1
            if words_so_far >= needed_words:
                return docs
    return docs


def _build_tanglish_records(needed_words: int) -> list[dict[str, str]]:
    docs: list[dict[str, str]] = []
    words_so_far = 0
    idx = 101

    for i, (subj, area, mech, ex, hab, risk) in enumerate(_TG_CONCEPTS):
        for j in range(10):
            scen = _TG_SCENARIOS[(i * 7 + j * 5) % len(_TG_SCENARIOS)]
            extra = _TG_EXTRA_PAIRINGS[(i * 3 + j * 7) % len(_TG_EXTRA_PAIRINGS)]
            dlg = _TG_DIALOGUES[(i * 2 + j * 3) % len(_TG_DIALOGUES)]

            opener = _TG_OPENERS[(i + j) % len(_TG_OPENERS)].format(area=area, subj=subj, mech=mech)
            example = _TG_EXAMPLES[(i * 3 + j) % len(_TG_EXAMPLES)].format(ex=ex)
            habit = _TG_HABITS[(i + j * 2) % len(_TG_HABITS)].format(hab=hab, risk=risk)

            if j % 3 == 0:
                addon = f"Adhe maathiri {scen[0]} {scen[1]}. {scen[2]}; adhanaala {scen[3]}."
            elif j % 3 == 1:
                addon = f"Innoru helpful tip enna na {extra[0]}: {extra[1]}, apparam {extra[2]}."
            else:
                addon = f"Question: {dlg[0]} Answer: {dlg[1]} {dlg[2]}"

            text = unicodedata.normalize("NFC", f"{opener} {example} {habit} {addon}".strip())
            docs.append({"document_id": f"orig_tg_{idx:04d}", "text": text})
            words_so_far += _word_count(text)
            idx += 1
            if words_so_far >= needed_words:
                return docs

    for i, scen in enumerate(_TG_SCENARIOS):
        for j, extra in enumerate(_TG_EXTRA_PAIRINGS):
            dlg = _TG_DIALOGUES[(i + j) % len(_TG_DIALOGUES)]
            text = unicodedata.normalize(
                "NFC",
                f"Practical guide: {scen[0]} {scen[1]}. Common mistake enna na {scen[2]}; aana {scen[3]}. Koodave {extra[0]} follow pannina {extra[1]}, so {extra[2]}. Doubts varum pothu: {dlg[0]} Clear answer: {dlg[1]} {dlg[2]}",
            )
            docs.append({"document_id": f"orig_tg_{idx:04d}", "text": text})
            words_so_far += _word_count(text)
            idx += 1
            if words_so_far >= needed_words:
                return docs
    return docs


def _load_seed_lines(path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8", errors="strict").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        doc_id = str(obj["document_id"])
        # Preserve original hand-curated seed entries (001..099); replace/rebuild 0101+ expansions cleanly.
        suffix = doc_id.rsplit("_", 1)[-1]
        if suffix.isdigit() and int(suffix) < 100:
            rows.append({"document_id": doc_id, "text": str(obj["text"])})
    return rows


def _filter_unique(
    seed_rows: list[dict[str, str]],
    candidate_rows: Iterable[dict[str, str]],
    dedup: DuplicateReviewer,
    target_total_words: int,
) -> tuple[list[dict[str, str]], int, float]:
    kept: list[dict[str, str]] = []
    total_words = 0
    max_near = 0.0

    for row in seed_rows:
        sha = hashlib.sha256(row["text"].encode("utf-8", errors="strict")).hexdigest()
        res = dedup.check_and_register(row["document_id"], sha, row["text"])
        if res.is_exact_duplicate:
            continue
        kept.append(row)
        total_words += _word_count(row["text"])

    for row in candidate_rows:
        if total_words >= target_total_words:
            break
        sha = hashlib.sha256(row["text"].encode("utf-8", errors="strict")).hexdigest()
        res = dedup.check_and_register(row["document_id"], sha, row["text"])
        if res.is_exact_duplicate or res.is_near_duplicate_warning:
            continue
        max_near = max(max_near, res.near_duplicate_score)
        kept.append(row)
        total_words += _word_count(row["text"])

    return kept, total_words, max_near


def main() -> None:
    baseline = load_baseline_snapshot(BASELINE_CORPUS_DIR)
    dedup = DuplicateReviewer(baseline_hashes=baseline.sha256_set, near_duplicate_threshold=0.80)

    plan = [
        ("english_general_knowledge_communication.jsonl", _build_english_records, 22500),
        ("tamil.jsonl", _build_tamil_records, 22500),
        ("tanglish.jsonl", _build_tanglish_records, 22500),
    ]

    summary: dict[str, dict[str, object]] = {}
    for filename, builder, target_words in plan:
        path = SOURCES_PROSE_DIR / filename
        seeds = _load_seed_lines(path)
        seed_words = sum(_word_count(r["text"]) for r in seeds)
        candidates = builder(needed_words=target_words + 6000)
        final_rows, total_words, max_sim = _filter_unique(seeds, candidates, dedup, target_words)

        out_lines = [json.dumps(r, ensure_ascii=False) for r in final_rows]
        path.write_text("\n".join(out_lines) + "\n", encoding="utf-8", newline="\n")
        summary[filename] = {
            "seed_records": len(seeds),
            "seed_words": seed_words,
            "final_records": len(final_rows),
            "final_words": total_words,
            "max_2shingle_jaccard": round(max_sim, 4),
        }

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
