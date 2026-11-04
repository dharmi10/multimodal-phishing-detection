"""
Generate data/raw/synthetic_v4.csv - the extra training data for layer 1 v4.

The problem being fixed: the legitimate half of the training corpus is almost
entirely casual personal chat from UK/US public corpora, plus the transactional
rows folded in for v3. It contains essentially no Indian government advisory
and no Indian retail promotion. Both registers are formal, urgent and full of
links and deadlines - the same surface features the smish class is made of - so
layer 1 reads a genuine UIDAI advisory or a genuine festive offer as phishing.

    120 genuine government / public-service advisories   label 0
    120 genuine promotional messages                     label 0
    120 fake government advisories                       label 1
    120 fake offers                                      label 1

Two design rules do the real work here.

1. SURFACE PARITY. A first draft of this file put shortened links in 60% of the
   genuine promotions and in none of the scams, and bare domains in 100% of the
   scams and none of the promotions. That hands the model a giveaway: "bit.ly"
   becomes a perfect legitimate marker and any bare domain a perfect scam
   marker, and the model learns the generator rather than the problem. So the
   link STYLE - none / bare domain / shortened / https-prefixed - is drawn from
   one plan per topic pair (STYLE_PLANS), and the genuine and fake rows of that
   pair get the same distribution. The sentence that carries the link comes
   from one shared pool too. Only the DOMAIN differs by class, which is the
   real signal: uidai.gov.in against uidai-verify.in.

2. SCAM COUNTERWEIGHT. Adding only legitimate advisories would teach the model
   that "Aadhaar", "KYC", "TRAI" and "offer" are safe words, which is precisely
   the opening a government-impersonation scam uses. Every legitimate topic
   therefore has fake counterparts sharing its vocabulary, differing in what
   they actually ask for: a real advisory informs, a fake one demands an action
   against a deadline.

Cleaning, which is what the model actually sees: clean_pipeline strips
http/www-prefixed URLs completely but NOT bare domains, so "bit.ly/3kQmTz"
survives as the tokens "bit ly 3kqmtz" and "uidai.gov.in" as "uidai gov"
("in" is a stopword). That is why the style plan matters at all - those tokens
reach the vectoriser.

Rows are deduplicated on the CLEANED text, both within this file and against
train_augmented.csv and test.csv, so nothing here collides with the existing
corpus or with the held-out split.

    python scripts/make_synthetic_v4.py

Two messages are deliberately absent, because they are the operator's held-out
test cases and must not appear in training in any form: the Sanchar Saathi
"report a suspicious call" advisory and the Ruparel Vivanza Byculla festive
offer. See EXCLUDED_MARKERS - the script refuses to write a row matching
either, and the DoT advisory about reporting international calls was removed
by hand for sitting too close to the first of them.
"""
import csv
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.clean_text import clean_pipeline  # noqa: E402

OUT_PATH = PROJECT_ROOT / "data" / "raw" / "synthetic_v4.csv"
TRAIN_AUG = PROJECT_ROOT / "data" / "processed" / "train_augmented.csv"
TEST = PROJECT_ROOT / "data" / "processed" / "test.csv"

SEED = 42
PER_CATEGORY = 120

LABEL_LEGIT = 0
LABEL_SMISH = 1

CATEGORY_GOVT = "govt_advisory"
CATEGORY_PROMO = "promotional"
CATEGORY_SCAM_GOVT = "scam_govt_impersonation"
CATEGORY_SCAM_OFFER = "scam_fake_offer"

SOURCE = "synthetic"

EXCLUDED_MARKERS = [
    ("sanchar saathi", "report"),
    ("sancharsaathi", "report"),
    ("safeguard your fellow citizens",),
    ("any floor one price",),
    ("ruparel",),
    ("vivanza",),
]

# --- link style parity ------------------------------------------------------
# Share of rows carrying each link style, per topic pair. The genuine and the
# fake category of a pair both use the same plan, so no style is a class
# giveaway. Figures are shares of the category, rounded to whole rows.
STYLE_NONE, STYLE_BARE, STYLE_SHORT, STYLE_HTTPS = "none", "bare", "short", "https"

STYLE_PLANS = {
    "govt": {STYLE_NONE: 0.33, STYLE_BARE: 0.55, STYLE_SHORT: 0.08, STYLE_HTTPS: 0.04},
    "offer": {STYLE_NONE: 0.30, STYLE_BARE: 0.25, STYLE_SHORT: 0.45, STYLE_HTTPS: 0.00},
}

# The sentence that carries a link. Shared by every category on purpose: if the
# genuine rows said "Visit" and the fake ones said "Click", the verb would do
# the classifying instead of the domain.
LINK_SUFFIXES = [
    "Visit {link}", "More details at {link}", "Check the status at {link}",
    "Click {link}", "Update at {link}", "Pay at {link}", "Register at {link}",
    "Details: {link}", "Complete it at {link}", "Apply at {link}",
    "Open {link}", "Go to {link}",
]

SHORT_LINKS = [
    "bit.ly/3kQmTz", "rb.gy/8vwq2", "cutt.ly/fest26", "tinyurl.com/ymx8p4d",
    "bit.ly/shopnow26", "t.ly/9xZr", "bit.ly/4pLmQa", "cutt.ly/x4Nmp",
    "rb.gy/kq72v", "tinyurl.com/3ab9ruc",
]

# Official domains, per topic. Used by the genuine rows.
LEGIT_DOMAINS = {
    "aadhaar": ["uidai.gov.in", "uidai.gov.in/my-aadhaar", "myaadhaar.uidai.gov.in"],
    "telecom": ["sancharsaathi.gov.in", "trai.gov.in", "sancharsaathi.gov.in/tafcop"],
    "bank": ["rbi.org.in", "rbi.org.in/commonperson", "cybercrime.gov.in"],
    "tax": ["incometax.gov.in", "epfindia.gov.in", "eportal.incometax.gov.in"],
    "utility": ["mahadiscom.in", "bescom.karnataka.gov.in", "igl.co.in",
                "delhijalboard.nic.in"],
    "civic": ["pgportal.gov.in", "parivahan.gov.in", "nhp.gov.in", "india.gov.in"],
    "retail": ["trendzy.in", "urbankart.in", "shopperslane.in", "stylebazaar.in"],
    "food": ["spiceroute.in", "tandoorexpress.in", "biryanibowl.in"],
    "travel": ["tripnest.in", "wanderholidays.in", "goflytravels.in"],
    "edu": ["scholarsacademy.in", "learnright.in", "nextstepcareers.in"],
    "property": ["greenfieldresidency.in", "skylineheights.in", "orchidtowers.in"],
}

# Look-alike domains, per topic. Used by the fake rows, chosen to match the
# story: a scam citing TRAI that links to epfo-claim.net is not a message
# anyone would send.
SCAM_DOMAINS = {
    "aadhaar": ["uidai-verify.in/kyc", "aadhaar-update.co/login",
                "myaadhaar-kyc.cc/verify"],
    "telecom": ["trai-portal.xyz/kyc", "dot-verification.site/connect",
                "sim-kyc-update.in/verify"],
    "bank": ["rbi-refund.online/verify", "secure-netbank.co/update",
             "sbi-rewards.in/claim"],
    "tax": ["incometax-refund.in/process", "epfo-claim.net/pf",
            "pan-reactivate.in/update"],
    "utility": ["billpay-support.cc/pay", "gas-subsidy-kyc.in/register",
                "power-connection.site/due"],
    "civic": ["mygov-grant.in/apply", "govt-scheme-portal.cc/register",
              "citizen-verify.site/doc"],
    "offer": ["rewards-claim.cc/win", "cashback-wallet.in/redeem",
              "bigsale-offer.site/order", "customercare-support.xyz/help",
              "prize-claim.online/winner", "mega-deal.cc/buy"],
}

# --- shared slot vocabulary -------------------------------------------------

APP_AADHAAR = ["the mAadhaar app", "the mAadhaar app on Play Store", "the DigiLocker app"]
APP_EPFO = ["the UMANG app", "the UMANG app on Play Store"]
APP_PENSION = ["the UMANG app", "the Jeevan Pramaan app"]

DEPARTMENTS = [
    "UIDAI", "TRAI", "The Department of Telecommunications",
    "The Reserve Bank of India", "EPFO", "The Income Tax Department",
    "MSEDCL", "Indraprastha Gas Limited", "The Cyber Crime Cell",
]

MONTHS = ["January", "March", "April", "July", "September", "October", "November", "December"]
DATES = ["05-11-2026", "12-11-2026", "18-11-2026", "30-11-2026", "15-12-2026",
         "31-12-2026", "20-01-2027", "28-02-2027"]
AMOUNTS = ["1,250", "2,480", "3,105", "860", "5,430", "12,900", "749", "18,302"]
BIG_AMOUNTS = ["25,000", "50,000", "1,00,000", "5,00,000", "2,50,000", "10,000"]
REF_NOS = ["SR20264118", "REQ8841207", "TKT-556210", "ACK0924117", "CMP/2026/4417",
           "DOC-77215", "RRN448120337", "URN7741029"]
LAST4 = ["4821", "7730", "1192", "6604", "2318", "9057"]

BRANDS_RETAIL = ["Trendzy Fashion", "UrbanKart", "Shoppers Lane", "Zivara Lifestyle",
                 "Metro Wardrobe", "Kapda & Co", "StyleBazaar"]
BRANDS_FOOD = ["Spice Route Kitchen", "Hungry Hippo", "Tandoor Express",
               "Chai Point Cafe", "Biryani Bowl", "Curry Leaf"]
BRANDS_TRAVEL = ["TripNest", "Wander Holidays", "GoFly Travels", "YatraMitra",
                 "BlueSky Stays"]
BRANDS_EDU = ["Scholars Academy", "LearnRight Institute", "NextStep Careers",
              "Apex Tutorials", "SkillForge"]
BRANDS_PROPERTY = ["Greenfield Residency", "Skyline Heights", "Lakeview Enclave",
                   "Orchid Towers", "Sunrise Meadows", "Maple Court"]

OFFER_CODES = ["FEST30", "SAVE500", "WELCOME20", "MONSOON15", "BIGDAY40",
               "FIRST250", "EXTRA10", "DIWALI25"]
DISCOUNTS = ["20%", "25%", "30%", "40%", "50%", "flat Rs.500", "flat Rs.1000", "15%"]
CITIES = ["Pune", "Thane", "Navi Mumbai", "Indore", "Jaipur", "Lucknow",
          "Coimbatore", "Nagpur", "Kochi", "Bhopal"]
TNC = ["T&C apply.", "T&C apply", "*T&C apply.", "Terms and conditions apply.",
       "T&C apply. Offer valid till stocks last."]

HELPLINES = ["1930", "14546", "1912", "1800-180-1947", "155260"]


def pick(items):
    return random.choice(items)


# --- base messages ----------------------------------------------------------
# Each entry is (function -> text, topic). The text is a COMPLETE message with
# no link in it; the link sentence is appended afterwards by apply_style, so
# the rate of each link style is controlled centrally rather than by whichever
# template happened to be drawn.

def govt_templates():
    return [
        (lambda: f"UIDAI never asks for your Aadhaar OTP over call or SMS. To lock or unlock your biometrics, use {pick(APP_AADHAAR)}.", "aadhaar"),
        (lambda: f"Your Aadhaar update request {pick(REF_NOS)} has been received. Processing usually takes up to 30 days.", "aadhaar"),
        (lambda: "Aadhaar holders may update address and mobile free of cost at any Aadhaar Seva Kendra. No agent is authorised to charge extra.", "aadhaar"),
        (lambda: "Your Aadhaar has been successfully linked to your bank account. No further action is needed from your side.", "aadhaar"),
        (lambda: f"The Aadhaar enrolment centre in {pick(CITIES)} will remain closed on {pick(DATES)} for a public holiday.", "aadhaar"),
        (lambda: "Dear citizen, you can check how many mobile connections are issued in your name through the TAFCOP facility. This service is free.", "telecom"),
        (lambda: "Lost your handset? A lost or stolen phone can be blocked through the CEIR facility. Keep your IMEI and police complaint number ready.", "telecom"),
        (lambda: "TRAI reminds subscribers that no operator will ask for KYC details over a phone call. Complaints can be registered through your operator's app.", "telecom"),
        (lambda: "TRAI advisory: SMS headers are registered to verified businesses. If a message claims to be from your bank but asks you to click a link, verify on the official site first.", "telecom"),
        (lambda: f"Your request to register in the Do Not Disturb list has been recorded under {pick(REF_NOS)}. It takes up to 7 days to take effect.", "telecom"),
        (lambda: "RBI awareness: never share your card PIN, CVV or OTP with anyone, including people claiming to be bank staff.", "bank"),
        (lambda: "RBI Kehta Hai: deposits up to Rs.5 lakh per depositor per bank are insured by DICGC. This is an awareness message.", "bank"),
        (lambda: "RBI awareness: before investing through any app, check that the entity is registered with the regulator.", "bank"),
        (lambda: f"Victim of online financial fraud? Report within the golden hour on the National Cyber Crime helpline {pick(HELPLINES)}. Early reporting improves the chance of recovery.", "bank"),
        (lambda: f"Cyber safety tip: no government officer will ask you to transfer money to a verification account. If in doubt, call {pick(HELPLINES)}.", "bank"),
        (lambda: "Cyber awareness: do not install screen-sharing apps at the request of an unknown caller.", "bank"),
        (lambda: f"EPFO: your passbook for {pick(MONTHS)} is now available on the member portal. View it through {pick(APP_EPFO)} after logging in with your UAN.", "tax"),
        (lambda: "EPFO reminder: keep your KYC updated with your employer so claim settlement is not delayed.", "tax"),
        (lambda: f"Your EPF claim {pick(REF_NOS)} has been settled and the amount credited to the bank account registered with your UAN.", "tax"),
        (lambda: f"Income Tax Department: the due date for filing your return for AY 2026-27 is {pick(DATES)}. Do not share your e-filing password with anyone.", "tax"),
        (lambda: "Income Tax: your return for AY 2026-27 has been processed. Any refund will be credited only to a pre-validated bank account.", "tax"),
        (lambda: "Income Tax reminder: link your PAN with Aadhaar to keep your PAN operative. No fee is payable to any agent for this.", "tax"),
        (lambda: f"Your Form 26AS for {pick(MONTHS)} has been updated with the latest TDS entries reported by your deductor.", "tax"),
        (lambda: f"MSEDCL: your electricity bill for {pick(MONTHS)} is Rs.{pick(AMOUNTS)}, due on {pick(DATES)}.", "utility"),
        (lambda: f"BESCOM: payment of Rs.{pick(AMOUNTS)} received against consumer number {pick(REF_NOS)}. Thank you.", "utility"),
        (lambda: f"Planned power interruption in parts of {pick(CITIES)} on {pick(DATES)} from 10:00 to 14:00 for maintenance work. Inconvenience is regretted.", "utility"),
        (lambda: f"Indraprastha Gas: your PNG bill for {pick(MONTHS)} is Rs.{pick(AMOUNTS)}. Pay by {pick(DATES)} to avoid late payment charges.", "utility"),
        (lambda: "Gas safety advisory: get your rubber tube and regulator checked once a year by an authorised technician.", "utility"),
        (lambda: f"Water supply in your area will remain affected on {pick(DATES)} due to pipeline repair work.", "utility"),
        (lambda: f"Your water bill for {pick(MONTHS)} is Rs.{pick(AMOUNTS)}. Due date {pick(DATES)}. Ignore if already paid.", "utility"),
        (lambda: f"Meter reading for consumer number {pick(REF_NOS)} was recorded on {pick(DATES)}. The bill will be issued shortly.", "utility"),
        (lambda: f"Grievance {pick(REF_NOS)} registered on the public grievance portal has been forwarded to the concerned department.", "civic"),
        (lambda: f"RTO notice: the fitness certificate for vehicle registration ending {pick(LAST4)} expires on {pick(DATES)}.", "civic"),
        (lambda: "Health advisory from the district administration: seasonal influenza cases are rising. Vaccination is available free at government health centres.", "civic"),
        (lambda: "Voter services: you can check your name in the electoral roll and apply for corrections at the nearest electoral registration office.", "civic"),
        (lambda: f"Pension advisory: life certificate for {pick(MONTHS)} can be submitted digitally through {pick(APP_PENSION)}. No visit to the bank branch is required.", "civic"),
        (lambda: f"Scholarship portal: applications for the {pick(MONTHS)} cycle are open until {pick(DATES)}. Only one application per student is permitted.", "civic"),
        (lambda: f"Passport Seva: your appointment for {pick(DATES)} is confirmed at the Regional Passport Office. Carry original documents.", "civic"),
        (lambda: f"Municipal corporation: property tax for the current year can be paid with a 5% rebate until {pick(DATES)}.", "civic"),
        (lambda: "Consumer helpline: complaints against a seller can be registered on the national consumer helpline. Keep your invoice ready before calling.", "civic"),
        (lambda: f"{pick(DEPARTMENTS)} has launched a public awareness drive on digital safety. Material is available in regional languages.", "civic"),
        (lambda: f"Reminder: the last date to submit your {pick(MONTHS)} self-assessment documents is {pick(DATES)}. No fee is charged.", "civic"),
        (lambda: f"Your application {pick(REF_NOS)} is under process. You will be informed by SMS once a decision is taken. No payment is required at any stage.", "civic"),
        (lambda: "Railway advisory: unreserved tickets can be booked through the official app. Beware of unofficial agents charging a premium.", "civic"),
    ]


def promo_templates():
    return [
        (lambda: f"{pick(BRANDS_RETAIL)}: End of season sale is live. Up to {pick(DISCOUNTS)} off on apparel and footwear. Use code {pick(OFFER_CODES)}. {pick(TNC)}", "retail"),
        (lambda: f"Flat {pick(DISCOUNTS)} off your next order at {pick(BRANDS_RETAIL)}. Offer valid till {pick(DATES)}. {pick(TNC)}", "retail"),
        (lambda: f"{pick(BRANDS_RETAIL)} new arrivals are here. Winter collection now in store and online. Members get early access.", "retail"),
        (lambda: f"Your {pick(BRANDS_RETAIL)} cart is waiting. Complete your order today and save {pick(DISCOUNTS)} with code {pick(OFFER_CODES)}. {pick(TNC)}", "retail"),
        (lambda: f"Thank you for shopping with {pick(BRANDS_RETAIL)}. You have earned {pick(AMOUNTS)} reward points. Redeem on your next purchase. {pick(TNC)}", "retail"),
        (lambda: f"{pick(BRANDS_RETAIL)} membership renewal: enjoy free delivery and early sale access for another year.", "retail"),
        (lambda: f"Last day: {pick(DISCOUNTS)} off at {pick(BRANDS_RETAIL)} ends tonight. Use {pick(OFFER_CODES)} at checkout. {pick(TNC)}", "retail"),
        (lambda: f"{pick(BRANDS_RETAIL)}: your order has shipped and will arrive by {pick(DATES)}. Enjoy {pick(DISCOUNTS)} off your next order with {pick(OFFER_CODES)}.", "retail"),
        (lambda: f"Exclusive for you: extra {pick(DISCOUNTS)} off at {pick(BRANDS_RETAIL)} this weekend only. Code {pick(OFFER_CODES)}. {pick(TNC)}", "retail"),
        (lambda: f"Sale extended at {pick(BRANDS_RETAIL)} by two days due to popular demand. Up to {pick(DISCOUNTS)} off across categories. {pick(TNC)}", "retail"),
        (lambda: f"Festive bonanza at {pick(BRANDS_RETAIL)}: assured gift on purchases above Rs.{pick(AMOUNTS)}. Visit your nearest store in {pick(CITIES)}. {pick(TNC)}", "retail"),
        (lambda: f"{pick(BRANDS_FOOD)}: Buy 1 Get 1 on all pizzas this weekend. Dine-in and takeaway. Use {pick(OFFER_CODES)} on the app.", "food"),
        (lambda: f"Hungry? {pick(BRANDS_FOOD)} is offering {pick(DISCOUNTS)} off orders above Rs.{pick(AMOUNTS)}. {pick(TNC)}", "food"),
        (lambda: f"{pick(BRANDS_FOOD)} has opened a new outlet in {pick(CITIES)}. Flat {pick(DISCOUNTS)} off for the first week. Walk in and taste the difference.", "food"),
        (lambda: f"Weekend brunch at {pick(BRANDS_FOOD)}, {pick(CITIES)}. Unlimited menu at Rs.{pick(AMOUNTS)} per person. {pick(TNC)}", "food"),
        (lambda: f"New at {pick(BRANDS_FOOD)}: festive thali available till {pick(DATES)}. Pre-order on the app and skip the queue.", "food"),
        (lambda: f"Refer a friend to {pick(BRANDS_FOOD)} and both of you get Rs.{pick(AMOUNTS)} off. Share your code {pick(OFFER_CODES)}. {pick(TNC)}", "food"),
        (lambda: f"{pick(BRANDS_FOOD)}: order above Rs.{pick(AMOUNTS)} and get a free dessert. Offer valid on the app till {pick(DATES)}. {pick(TNC)}", "food"),
        (lambda: f"{pick(BRANDS_PROPERTY)}, {pick(CITIES)}: 2 and 3 BHK homes ready to move in. Site visit open all week. {pick(TNC)}", "property"),
        (lambda: f"Limited homes left at {pick(BRANDS_PROPERTY)}, {pick(CITIES)}. Possession from {pick(MONTHS)}. Call our sales desk for a site visit. RERA registered project.", "property"),
        (lambda: f"{pick(BRANDS_PROPERTY)}: festive benefit on bookings made before {pick(DATES)}. Sample flat open 10am to 7pm. {pick(TNC)}", "property"),
        (lambda: f"Invest in {pick(CITIES)}: plots at {pick(BRANDS_PROPERTY)} starting Rs.{pick(AMOUNTS)} per sq ft. Clear title, bank loans available. {pick(TNC)}", "property"),
        (lambda: f"Monsoon offer at {pick(BRANDS_PROPERTY)}: no floor rise charges on bookings this month. Visit the site office in {pick(CITIES)}. {pick(TNC)}", "property"),
        (lambda: f"Open house at {pick(BRANDS_PROPERTY)} on {pick(DATES)}, 11am to 6pm. Refreshments and on-site loan assistance.", "property"),
        (lambda: f"{pick(BRANDS_TRAVEL)}: domestic flight fares from Rs.{pick(AMOUNTS)}. Book by {pick(DATES)} with code {pick(OFFER_CODES)}. {pick(TNC)}", "travel"),
        (lambda: f"Holiday packages to Goa and Kerala from Rs.{pick(AMOUNTS)} per person at {pick(BRANDS_TRAVEL)}. EMI options available.", "travel"),
        (lambda: f"{pick(BRANDS_TRAVEL)}: hotels in {pick(CITIES)} at up to {pick(DISCOUNTS)} off. Free cancellation on most bookings. {pick(TNC)}", "travel"),
        (lambda: f"Your trip to {pick(CITIES)} is coming up. Add a cab or an airport transfer from {pick(BRANDS_TRAVEL)} and save {pick(DISCOUNTS)}. {pick(TNC)}", "travel"),
        (lambda: f"{pick(BRANDS_TRAVEL)} alert: fares to your saved destination have dropped. {pick(TNC)}", "travel"),
        (lambda: f"{pick(BRANDS_TRAVEL)}: visa assistance and travel insurance now available with every international booking.", "travel"),
        (lambda: f"{pick(BRANDS_EDU)}: admissions open for the {pick(MONTHS)} batch. Weekend classes available. Call the centre for details.", "edu"),
        (lambda: f"Free demo class at {pick(BRANDS_EDU)} this Saturday. Seats are limited. {pick(TNC)}", "edu"),
        (lambda: f"{pick(BRANDS_EDU)}: scholarship test on {pick(DATES)}. Up to {pick(DISCOUNTS)} waiver on course fees for qualifying students. {pick(TNC)}", "edu"),
        (lambda: f"Upskill this {pick(MONTHS)} with {pick(BRANDS_EDU)}. Certificate courses in data analytics and digital marketing. EMI from Rs.{pick(AMOUNTS)} per month.", "edu"),
        (lambda: f"{pick(BRANDS_EDU)} placement drive on {pick(DATES)} for enrolled students. Carry two copies of your resume.", "edu"),
    ]


def scam_govt_templates():
    return [
        (lambda: "URGENT: Your Aadhaar has been suspended due to incomplete KYC. Re-verify within 24 hours or your benefits will be stopped.", "aadhaar"),
        (lambda: f"Dear customer, your Aadhaar card will be deactivated today. Failure to comply will attract a penalty of Rs.{pick(AMOUNTS)}.", "aadhaar"),
        (lambda: "Aadhaar alert! Your biometric details have been misused in another state. Block it now to avoid legal action.", "aadhaar"),
        (lambda: "Your Aadhaar-linked SIM is being used for fraudulent transactions. Secure it now and share the OTP with our verification officer.", "aadhaar"),
        (lambda: f"FINAL NOTICE: Aadhaar re-verification pending since {pick(MONTHS)}. Your ration and LPG benefits stop tonight unless completed.", "aadhaar"),
        (lambda: "IMPORTANT: your KYC expires today. Update now, otherwise your account and all linked services will be suspended permanently.", "aadhaar"),
        (lambda: "Your mobile number will be disconnected in 2 hours by TRAI as your documents are not verified. Complete verification now.", "telecom"),
        (lambda: "TRAI FINAL NOTICE: All outgoing services on your number stop today at midnight. Re-submit KYC or call our helpdesk immediately.", "telecom"),
        (lambda: "Department of Telecom: your number has been linked to an illegal activity report. To avoid disconnection and police action, verify within 3 hours.", "telecom"),
        (lambda: f"Your SIM will be blocked on {pick(DATES)} as the address proof submitted has been rejected. Re-upload immediately to keep services active.", "telecom"),
        (lambda: "NOTICE: your number was found in a fraud investigation database. Verification is mandatory within 6 hours to avoid permanent suspension.", "telecom"),
        (lambda: "RBI ALERT: your bank account is frozen under new guidelines. Re-activate within 12 hours by updating your details.", "bank"),
        (lambda: f"RBI refund of Rs.{pick(AMOUNTS)} is pending in your name. Claim before {pick(DATES)}. Unclaimed amounts will be forfeited.", "bank"),
        (lambda: "NOTICE: A case has been registered against your Aadhaar in a money laundering investigation. Join the digital hearing immediately to avoid arrest.", "bank"),
        (lambda: f"Cyber Cell: your number is under digital arrest proceedings. Do not disclose this to anyone. Pay the verification deposit of Rs.{pick(AMOUNTS)} to close the case.", "bank"),
        (lambda: f"Your net banking will be deactivated today as PAN is not updated. Complete the update to avoid a service charge of Rs.{pick(AMOUNTS)}.", "bank"),
        (lambda: f"EPFO: your PF withdrawal of Rs.{pick(AMOUNTS)} is on hold. Verify your UAN and bank details now to release the payment.", "tax"),
        (lambda: f"Income Tax refund of Rs.{pick(AMOUNTS)} has been approved but could not be credited. Update your account within 24 hours.", "tax"),
        (lambda: f"INCOME TAX NOTICE: discrepancy found in your return. Respond within 48 hours or a penalty of Rs.{pick(AMOUNTS)} will be levied.", "tax"),
        (lambda: f"Your PAN card has been blocked for non-linking. Re-activate immediately. Last chance before {pick(DATES)}.", "tax"),
        (lambda: f"EPFO alert: an unauthorised withdrawal request of Rs.{pick(AMOUNTS)} was received on your UAN. Cancel it now if this was not you.", "tax"),
        (lambda: "ELECTRICITY NOTICE: your connection will be disconnected tonight at 9:30 PM as the previous bill was not updated. Contact the officer immediately.", "utility"),
        (lambda: "Dear consumer, your gas subsidy has been stopped. Re-register your KYC today to continue receiving the subsidy.", "utility"),
        (lambda: f"Water board alert: unpaid dues of Rs.{pick(AMOUNTS)} found against your connection. Pay within 6 hours to avoid disconnection.", "utility"),
        (lambda: f"Your electricity meter has been flagged for tampering. A penalty of Rs.{pick(AMOUNTS)} is due. Settle it today to avoid an FIR.", "utility"),
        (lambda: f"Govt scheme: you are eligible for a grant of Rs.{pick(AMOUNTS)} under a new welfare programme. Register before {pick(DATES)}.", "civic"),
        (lambda: "Your ration card is being cancelled under the new verification drive. Submit documents within 24 hours to keep it active.", "civic"),
        (lambda: "PENSION ALERT: your life certificate has failed verification. Re-submit immediately or this month's pension will be withheld.", "civic"),
        (lambda: f"Vehicle registration ending {pick(LAST4)} has an unpaid challan of Rs.{pick(AMOUNTS)}. Pay now to avoid court proceedings.", "civic"),
        (lambda: "Police verification pending for your address. Complete it online within 24 hours or your documents will be marked invalid.", "civic"),
        (lambda: f"Final reminder: verification pending on your file {pick(REF_NOS)}. Complete within 2 hours. Ignore this message and legal action will follow.", "civic"),
        (lambda: f"Your scholarship application {pick(REF_NOS)} will be rejected unless bank details are confirmed before {pick(DATES)}.", "civic"),
    ]


def scam_offer_templates():
    return [
        (lambda: f"Congratulations! You have won Rs.{pick(BIG_AMOUNTS)} in the festive lucky draw. Claim your prize within 24 hours before it expires.", "offer"),
        (lambda: f"Your number has been selected for a cash prize of Rs.{pick(BIG_AMOUNTS)}. To receive the amount, submit your bank details and pay the processing fee.", "offer"),
        (lambda: f"CASHBACK ALERT: Rs.{pick(AMOUNTS)} cashback is pending in your wallet. Verify your card to credit it instantly.", "offer"),
        (lambda: f"You have unclaimed reward points worth Rs.{pick(AMOUNTS)} expiring tonight. Redeem now by entering your card number.", "offer"),
        (lambda: f"LAST CHANCE: iPhone at Rs.{pick(AMOUNTS)} only in today's flash sale. Limited pieces. Order now with advance payment.", "offer"),
        (lambda: "Flat 90% off on all electronics today only! Pay in advance to reserve stock. Offer closes in 1 hour.", "offer"),
        (lambda: f"Work from home and earn Rs.{pick(AMOUNTS)} daily. No experience needed. Register and pay a refundable registration fee to start today.", "offer"),
        (lambda: f"Your KYC for the reward programme is incomplete, so your Rs.{pick(AMOUNTS)} gift voucher is blocked. Complete it within 3 hours.", "offer"),
        (lambda: f"Loan approved! Rs.{pick(BIG_AMOUNTS)} ready to disburse with no documents. Accept the offer and pay the insurance charge to receive funds.", "offer"),
        (lambda: "You are today's lucky winner of a brand new car in our anniversary draw! Confirm your claim. Processing charges apply.", "offer"),
        (lambda: f"Double your money in 30 days with a guaranteed return plan. Limited slots. Start with Rs.{pick(AMOUNTS)}.", "offer"),
        (lambda: "Your parcel could not be delivered due to incomplete address. Pay Rs.49 redelivery charge within 12 hours or it will be returned.", "offer"),
        (lambda: f"Electricity bill cashback of Rs.{pick(AMOUNTS)} approved. Claim by entering your registered card and OTP.", "offer"),
        (lambda: f"FREE recharge worth Rs.{pick(AMOUNTS)} for all users this weekend! Claim yours before the offer ends tonight.", "offer"),
        (lambda: f"Your credit card reward of Rs.{pick(AMOUNTS)} will lapse today. Redeem immediately and share the OTP to confirm.", "offer"),
        (lambda: "Exclusive invite: invest in a pre-launch project and get assured returns of 40% in 6 months. Book your slot with a token amount.", "offer"),
        (lambda: "Dear user, you have been upgraded to premium membership free. Activate by verifying your debit card details now.", "offer"),
        (lambda: f"Hotel booking refund of Rs.{pick(AMOUNTS)} is stuck. Share your UPI PIN to receive the refund instantly.", "offer"),
        (lambda: f"Job offer confirmed at a leading company with a salary of Rs.{pick(BIG_AMOUNTS)} per month. Pay the security deposit to block your joining date.", "offer"),
        (lambda: f"Scholarship of Rs.{pick(BIG_AMOUNTS)} sanctioned for your child. Confirm bank details before {pick(DATES)} or it will be released to another candidate.", "offer"),
        (lambda: f"Your order of Rs.{pick(AMOUNTS)} is on hold. Re-confirm payment within 2 hours or the item will be cancelled and the amount forfeited.", "offer"),
        (lambda: f"Gift voucher worth Rs.{pick(AMOUNTS)} from our anniversary sale is reserved in your name. Collect it today before it is reassigned.", "offer"),
        (lambda: "Your SIM has won a lucky draw sponsored by a leading brand. Submit your details to receive the prize at your address.", "offer"),
        (lambda: f"Limited time: buy a mobile worth Rs.{pick(BIG_AMOUNTS)} at 80% discount in today's clearance sale. Advance booking only.", "offer"),
        (lambda: f"Instant personal loan of Rs.{pick(BIG_AMOUNTS)} pre-approved against your number. No CIBIL check. Apply with a small file charge.", "offer"),
    ]


# --- link styling -----------------------------------------------------------

def style_counts(plan, total):
    """Whole-row counts per style, the remainder going to the largest share."""
    counts = {style: int(round(share * total)) for style, share in plan.items()}
    drift = total - sum(counts.values())
    if drift:
        biggest = max(plan, key=lambda s: plan[s])
        counts[biggest] += drift
    return counts


def apply_style(text, style, topic, legit):
    """Append the link sentence for `style`, or return the text unchanged."""
    if style == STYLE_NONE:
        return text

    if style == STYLE_SHORT:
        link = pick(SHORT_LINKS)
    else:
        pool = (LEGIT_DOMAINS if legit else SCAM_DOMAINS).get(topic)
        if not pool:
            pool = LEGIT_DOMAINS["civic"] if legit else SCAM_DOMAINS["civic"]
        link = pick(pool)
        if style == STYLE_HTTPS:
            link = "https://" + link

    return f"{text} {pick(LINK_SUFFIXES).format(link=link)}."


# --- assembly ---------------------------------------------------------------

def build(templates, total, label, category, plan, legit, taken_clean, stats):
    """
    Produce `total` rows whose CLEANED text is distinct and unseen.

    Deduplication is on clean_pipeline output rather than the raw string,
    because that is what the vectoriser sees: two rows differing only in an
    amount clean down to the same token sequence and would be two copies of one
    training example. `taken_clean` carries the cleaned text already claimed by
    the existing corpus and by earlier categories, and grows as rows are added.
    """
    wanted = style_counts(plan, total)
    order = [s for s, n in wanted.items() for _ in range(n)]
    random.shuffle(order)

    rows, attempts = [], 0
    dropped_internal = dropped_corpus = 0

    while len(rows) < total and attempts < total * 400:
        attempts += 1
        index = len(rows)
        maker, topic = templates[index % len(templates)] if index < len(templates) \
            else pick(templates)
        text = " ".join(apply_style(maker(), order[index], topic, legit).split())

        check_excluded(text)
        cleaned = clean_pipeline(text)
        if not cleaned:
            continue
        if cleaned in stats["corpus"]:
            dropped_corpus += 1
            continue
        if cleaned in taken_clean:
            dropped_internal += 1
            continue

        taken_clean.add(cleaned)
        rows.append({"text": text, "label": label, "category": category,
                     "source": SOURCE})

    if len(rows) < total:
        raise RuntimeError(
            f"{category}: only {len(rows)} distinct-after-cleaning rows from "
            f"{len(templates)} templates - widen the slot vocabulary")

    stats["dropped"][category] = {"internal": dropped_internal,
                                  "corpus": dropped_corpus,
                                  "candidates": attempts}
    return rows


def check_excluded(text: str) -> None:
    """Refuse to emit anything resembling the operator's two test messages."""
    lowered = text.lower()
    for marker in EXCLUDED_MARKERS:
        if all(part in lowered for part in marker):
            raise RuntimeError(
                f"generated row overlaps an excluded test message {marker}: {text}")


def existing_cleaned():
    """Cleaned text already present in the training and test corpora."""
    import pandas as pd

    seen = set()
    for path in (TRAIN_AUG, TEST):
        frame = pd.read_csv(path)
        column = "cleaned_text" if "cleaned_text" in frame.columns else "text"
        values = frame[column].fillna("")
        if column == "text":
            values = values.apply(clean_pipeline)
        seen.update(v for v in values if v)
    return seen


def main() -> int:
    random.seed(SEED)

    corpus = existing_cleaned()
    print(f"existing cleaned rows (train_augmented + test): {len(corpus):,}")

    stats = {"corpus": corpus, "dropped": {}}
    taken = set()

    rows = []
    rows += build(govt_templates(), PER_CATEGORY, LABEL_LEGIT, CATEGORY_GOVT,
                  STYLE_PLANS["govt"], True, taken, stats)
    rows += build(promo_templates(), PER_CATEGORY, LABEL_LEGIT, CATEGORY_PROMO,
                  STYLE_PLANS["offer"], True, taken, stats)
    rows += build(scam_govt_templates(), PER_CATEGORY, LABEL_SMISH,
                  CATEGORY_SCAM_GOVT, STYLE_PLANS["govt"], False, taken, stats)
    rows += build(scam_offer_templates(), PER_CATEGORY, LABEL_SMISH,
                  CATEGORY_SCAM_OFFER, STYLE_PLANS["offer"], False, taken, stats)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["text", "label", "category", "source"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nwrote {len(rows)} rows -> {OUT_PATH.relative_to(PROJECT_ROOT)}")
    print(f"  distinct raw texts     : {len({r['text'] for r in rows})}")
    print(f"  distinct cleaned texts : {len({clean_pipeline(r['text']) for r in rows})}")
    print("\ncandidates discarded while building (duplicate after cleaning):")
    for category, drop in stats["dropped"].items():
        print(f"  {category:26} internal={drop['internal']:4}  "
              f"vs corpus={drop['corpus']:3}  (from {drop['candidates']} draws)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
