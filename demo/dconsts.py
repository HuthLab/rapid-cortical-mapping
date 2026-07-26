PERM_TRIALS = 1000
PERM_BLOCKLEN = 10

SUBJECTS = ['UTS02', 'UTS03', 'UTS09', 'UTS10']
FEATURES = ['english1000', 'articulatory', 'spectral']
        
# stories for training reference encoding models
RSTORIES = ['alternateithicatom', 'souls', 'avatar', 'legacy', 'odetostepfather', 'undertheinfluence', 'howtodraw', 'myfirstdaywiththeyankees', 'naked', 'life', 'stagefright', 'tildeath', 'sloth', 'exorcism', 'haveyoumethimyet', 'adollshouse', 'inamoment', 'theclosetthatateeverything', 'adventuresinsayingyes', 'buck', 'swimmingwithastronauts', 'thatthingonmyarm', 'eyespy', 'itsabox', 'hangtime']
# stories for training within-participant and cross-participant goal models 
GSTORIES = ['alternateithicatom', 'souls', 'avatar', 'legacy', 'odetostepfather', 'undertheinfluence', 'howtodraw', 'myfirstdaywiththeyankees', 'stagefright', 'tildeath', 'theclosetthatateeverything', 'adventuresinsayingyes', 'buck', 'swimmingwithastronauts', 'eyespy', 'itsabox', 'hangtime']
# movies for training within-participant and cross-participant goal models 
GMOVIES = ['float', 'lifted', 'theblueumbrella', 'walle', 'up', 'partlycloudy', 'piper', 'presto']
# stories for training full data ceiling
CSTORIES = ['breakingupintheageofgoogle', 'treasureisland', 'shoppinginchina', 'onlyonewaytofindout', 'penpal', 'goingthelibertyway', 'kiksuya', 'thepostmanalwayscalls', 'backsideofthestorm', 'sweetaspie', 'thetiniestbouquet', 'lifeanddeathontheoregontrail', 'thefreedomridersandme', 'thumbsup', 'becomingindian', 'waitingtogo', 'singlewomanseekingmanwich', 'whenmothersbullyback', 'superheroesjustforeachother', 'gpsformylostidentity', 'catfishingstrangerstofindmyself', 'christmas1940', 'stumblinginthedark', 'forgettingfear', 'bluehope', 'lifereimagined', 'ifthishaircouldtalk', 'againstthewind']
# simulation stories used for estimating selectivity
SSTORIES = ['goldiethegoldfish', 'quietfire', 'cocoonoflove', 'comingofageondeathrow', 'leavingbaghdad', 'mybackseatviewofagreatromance', 'reachingoutbetweenthebars', 'afatherscover', 'wildwomenanddancingqueens', 'notontheusualtour', 'food']
# test stories used for computing prediction performance 
TSTORIES = [f'wheretheressmoke_{repeat}' for repeat in range(5)]