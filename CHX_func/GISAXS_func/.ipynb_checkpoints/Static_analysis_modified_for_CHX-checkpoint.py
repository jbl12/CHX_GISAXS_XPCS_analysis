# -*- coding: utf-8 -*-
"""
Last modified date 03/2025

@author: Peco, Benli


Can be used to do:
extract intensity vs time
extract amplification factors
linear theory analysis: first extract R and then fit them with long wave form and with orchart term
visualize the R vs q plots and fitting them
chi square optimization for the linear theory
"""

from scipy import optimize #for curve fitting
# from tqdm import tqdm_notebook as tqdm #for progress bar
from tqdm.notebook import tqdm #for progress bar

from scipy import interpolate as sci_interpolate
from scipy.signal import savgol_filter as sg1

'''
The following code is use latex computer modern font for all plots and enable latex..
doesn't work on the CHX cluster but should work on your local computer
'''
# from matplotlib import rc
# import matplotlib.pylab as plt
# rc('font', **{'family': 'serif', 'serif': ['Computer Modern']})
# rc('text', usetex=True)
import matplotlib as mpl
import matplotlib.patches as patches
mpl.rcParams.update(mpl.rcParamsDefault)
mpl.rcParams['font.family'] = "serif"
mpl.rcParams.update({'font.size': 12})
mpl.rcParams.update({'figure.figsize': (7.2,4.45)})
# rc('font', **{'family': 'serif', 'serif': ['Computer Modern']})
# rc('text', usetex=True)





mpl.rcParams.update({'xtick.labelsize': 15})

mpl.rcParams.update({'ytick.labelsize': 15})

mpl.rcParams.update({'font.size': 14})

mpl.rcParams.update({'figure.autolayout': True})

mpl.rcParams.update({'axes.titlesize': 15})

mpl.rcParams.update({'axes.labelsize': 15})

mpl.rcParams.update({'lines.linewidth': 2})

mpl.rcParams.update({'lines.markersize': 6})

mpl.rcParams.update({'legend.fontsize': 13})

mpl.rcParams.update({'legend.fontsize': 13})


# #define your sample's materials critical angle, moved to the pipeline
# alpha_c = 0.185*(np.pi/180) #silicon .

#ccd positions during data acquisition
ccdx=0
ccdz=0

#incident beam info
x0 = center[::-1][0] #the beam centers are reculated. the python notebook has to be run before you assign this value  #md['beam_center_x'] ##
y0 = center[::-1][1]# md['beam_center_y'] ##
ccdx0=0
ccdz0=0

#the following are detector distance, Energy and incident angles.
#it depends on how the metadata is written in your HDF5 file. disabled for now
# d=md['det_distance'] ##
# E=md['photon_energy']*1.602*1E-19 ##

d=md['eiger4m_single_det_distance']*1000 ##
Energy=md['eiger4m_single_photon_energy']*1.602*1E-19 ##

alpha_i=float(md['incident angle'])*(np.pi/180) ##

#time used to take a single frame
datatakingtime = float(md['acquire period'])  #md['cam_acquire_period'] ##


############################################################################################################
########   xxxxxxxxxxxxxxxxxxxxxxxxxxxxx  q calculation start   xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx ############
############################################################################################################

def plot_a_detector_image(n, color_min=0.01, color_max=0, crop = (None,None,None,None), show_q = True, color_map=plt.cm.jet, save = 0, show_subtitle = True, movieframe = 1): #cmap=cmap_albula
    '''
    in crop .. (vetical_min,vertical_max,horizontal_min,horizontal_max)
    Plot a detector image ... summing available. 
    '''
    movieframe = n[0]
    #put n as an array
    image = FD.rdframe(n[0])
    original_dimension = np.shape(image)[0]
    for i in tqdm(n[1:]):
        image += FD.rdframe(i)
    max_intensity_scattering = np.max(image[0:2100,0:900])
    image  = image[crop[0]:crop[1],crop[2]:crop[3]]
#     image[image == 0.] = np.nan #convert 0 to nan beause we will be doing log scale 
#     image = image + np.ones(np.shape(image)) #* 1E-3
    if color_max == 0:
        color_max = max_intensity_scattering #//2
    
    
    #determine the dimensions of the cropped image
    dimension = np.shape(image)
    if crop[0] == None:
        start_q_z = 0
    else:
        start_q_z = crop[0]
    if crop[1] == None:
        end_q_z = dimension[0]
    else:
        end_q_z = crop[1]
    if crop[2] == None:
        start_q_parallel = 0
    else:
        start_q_parallel = crop[2]
    if crop[3] == None:
        end_q_parallel = dimension[1]
    else:
        end_q_parallel = crop[3]
    
    q_parallel_min = np.round(convert_pixel_to_q(start_q_parallel,dimension[1])[1],decimals=3)
    q_parallel_max = np.round(convert_pixel_to_q(end_q_parallel,dimension[1])[1],decimals=3)
    q_z_min = np.round(convert_pixel_to_q(dimension[0],start_q_z)[2],decimals=3)
    q_z_max = np.round(convert_pixel_to_q(dimension[0],end_q_z)[2],decimals=3)
# extent=[horizontal_min,horizontal_max,vertical_min,vertical_max].
    
    
    #determine the a proper size for the image
    x, y = 8*(dimension[0]/original_dimension),8*(dimension[1]/original_dimension)
    if x < 8:
        multiply_factor = 8/x
    else:
        multiply_factor = 1
    x, y = x*multiply_factor, y*multiply_factor
#     if save == 1:
#         plt.figure(figsize=np.round((3.5,3.5*(y/(x+y))),decimals=0))
#     else:
#     x,y = 4,4
    plt.figure(figsize=np.round((x,y),decimals=0))
    ax = plt.gca()
    if show_q == True:
        im = ax.imshow(image, origin = 'lower',\
                       cmap=color_map, norm=LogNorm(vmin=color_min, vmax=color_max),\
                       extent = [q_parallel_min,q_parallel_max,q_z_min,q_z_max],\
                      interpolation='none') #insert after image, --- norm=LogNorm(vmin=color_min, vmax=color_max),       vmin = color_min , vmax = color_max,
        ax.set_ylabel(r'$q_z$ [$nm^{-1}$]')
        ax.set_xlabel(r'$q_{//}$ [$nm^{-1}$]')
    else:
        im = ax.imshow(image, origin = 'lower',\
                   cmap=color_map, norm=LogNorm(vmin=color_min, vmax=color_max),\
                  interpolation='none') #insert after image, --- norm=LogNorm(vmin=color_min, vmax=color_max),       vmin = color_min , vmax = color_max,
        ax.set_ylabel(r'Pixels')
        ax.set_xlabel(r'Pixels')
    
    # create an axes on the right side of ax. The width of cax will be 5%
    # of ax and the padding between cax and ax will be fixed at 0.05 inch.
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.05)
    plt.colorbar(im, cax=cax)
    
    
    if show_subtitle == True:
        # None
        ax.set_title('Detector images summed over frames No. ' + str(n[0]) + ' to No. ' + str(n[-1]) + ' ')
    
    if save == 1:
        # current date and time
        now = datetime.now()
        # timestamp = datetime.timestamp(now)
        now = str(now)
        now = now.replace('-','')
        now = now.replace(':','')
        now = now.replace(' ','')
        index = now.index('.')
        now = now[:index]

        try:
            uid
        except NameError:
            print("well, uid WASN'T defined! saving in primary folder")
            fp = data_dir + '%s_'%(uid) +'/' + 'static_analysis/'+ manual_name +'Detector_image_' + str(n[0])  + '_to_' + str(n[-1]) + '_'+ now + '.png'
        else:
            print("uid was defined. Saving in respective folder")
            directory_exists = os.path.isdir(data_dir + '%s_'%(uid) +'/' + 'static_analysis/' + 'Speckle_movie/')
            if directory_exists == False:
                os.makedirs(data_dir + '%s_'%(uid) +'/' + 'static_analysis/' +'Speckle_movie/')
#             fp = '/home/pmyint/' + '%s_'%(uid) +'/' +'Detector_image_' + str(n[0])  + '_to_' + str(n[-1]) + '_'+ now + '.pdf'
            fp = data_dir + '%s_'%(uid) +'/' + 'static_analysis/' +'Speckle_movie/' + str(movieframe) + '.png'
        
        plt.savefig(fp,bbox_inches='tight') # 
    plt.show()


### function with ROI and I0 patches on the detector image
def plot_a_detector_image_patch(n, color_min=0.01, color_max=0, crop = (None,None,None,None), show_q = True, color_map=plt.cm.jet, save = 0, show_subtitle = True): #cmap=cmap_albula
    '''
    in crop .. (vetical_min,vertical_max,horizontal_min,horizontal_max)
    Plot a detector image ... summing available. 
    '''
    #put n as an array
    for j in range(len(n)):
        image = FD.rdframe(n[0])
    original_dimension = np.shape(image)[0]
    for i in tqdm(n[1:]):
        image += FD.rdframe(i)
    max_intensity_scattering = np.max(image[0:2100,0:900])
    image  = image[crop[0]:crop[1],crop[2]:crop[3]]
#     image[image == 0.] = np.nan #convert 0 to nan beause we will be doing log scale 
#     image = image + np.ones(np.shape(image)) #* 1E-3
    if color_max == 0:
        color_max = max_intensity_scattering #//2
    
    
    #determine the dimensions of the cropped image
    dimension = np.shape(image)
    if crop[0] == None:
        start_q_z = 0
    else:
        start_q_z = crop[0]
    if crop[1] == None:
        end_q_z = dimension[0]
    else:
        end_q_z = crop[1]
    if crop[2] == None:
        start_q_parallel = 0
    else:
        start_q_parallel = crop[2]
    if crop[3] == None:
        end_q_parallel = dimension[1]
    else:
        end_q_parallel = crop[3]
    
    q_parallel_min = np.round(convert_pixel_to_q(start_q_parallel,dimension[1])[1],decimals=3)
    q_parallel_max = np.round(convert_pixel_to_q(end_q_parallel,dimension[1])[1],decimals=3)
    q_z_min = np.round(convert_pixel_to_q(dimension[0],start_q_z)[2],decimals=3)
    q_z_max = np.round(convert_pixel_to_q(dimension[0],end_q_z)[2],decimals=3)
# extent=[horizontal_min,horizontal_max,vertical_min,vertical_max].
    
    
    #determine the a proper size for the image
    x, y = 8*(dimension[0]/original_dimension),8*(dimension[1]/original_dimension)
    if x < 8:
        multiply_factor = 8/x
    else:
        multiply_factor = 1
    x, y = x*multiply_factor, y*multiply_factor
#     if save == 1:
#         plt.figure(figsize=np.round((3.5,3.5*(y/(x+y))),decimals=0))
#     else:
    plt.figure(figsize=np.round((x,y),decimals=0))
    ax = plt.gca()
    if show_q == True:
        im = ax.imshow(image, origin = 'lower',\
                       cmap=color_map, norm=LogNorm(vmin=color_min, vmax=color_max),\
                       extent = [q_parallel_min,q_parallel_max,q_z_min,q_z_max],\
                      interpolation='none') #insert after image, --- norm=LogNorm(vmin=color_min, vmax=color_max),       vmin = color_min , vmax = color_max,
        ax.set_ylabel(r'$q_z$ [$nm^{-1}$]')
        ax.set_xlabel(r'$q_{//}$ [$nm^{-1}$]')
    else:
        im = ax.imshow(image, origin = 'lower',\
                   cmap=color_map, norm=LogNorm(vmin=color_min, vmax=color_max),\
                  interpolation='none') #insert after image, --- norm=LogNorm(vmin=color_min, vmax=color_max),       vmin = color_min , vmax = color_max,
        ax.set_ylabel(r'Pixels')
        ax.set_xlabel(r'Pixels')
    
    # create an axes on the right side of ax. The width of cax will be 5%
    # of ax and the padding between cax and ax will be fixed at 0.05 inch.
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.05)
    plt.colorbar(im, cax=cax)
    
    # Create a Rectangle patch
    rect1 = patches.Rectangle((xslicestart, yslicestart), xsliceend-xslicestart, ysliceend-yslicestart, linewidth=1, edgecolor='r', facecolor='none')
    rect2 = patches.Rectangle((I0_left, I0_bottom), I0_right-I0_left, I0_top-I0_bottom, linewidth=1, edgecolor='b', facecolor='none')

    # Add the patch to the Axes
    ax.add_patch(rect1)
    ax.add_patch(rect2)
    
    if show_subtitle == True:
        ax.set_title('Detector images summed over frames No. ' + str(n[0]) + ' to No. ' + str(n[-1]) + ' ')
    
    if save == 1:
        # current date and time
        now = datetime.now()
        # timestamp = datetime.timestamp(now)
        now = str(now)
        now = now.replace('-','')
        now = now.replace(':','')
        now = now.replace(' ','')
        index = now.index('.')
        now = now[:index]

        try:
            uid
        except NameError:
            print("well, uid WASN'T defined! saving in primary folder")
            fp = data_dir + manual_name +'Detector_image_' + str(n[0])  + '_to_' + str(n[-1]) + '_'+ now + '.pdf'
        else:
            print("uid was defined. Saving in respective folder")
            # directory_exists = os.path.isdir(data_dir + '%s_'%(uid) +'/' + 'static_analysis/' + 'Speckle_movie/')
            directory_exists = os.path.isdir(data_dir + '%s_'%(uid) +'/' + 'static_analysis/')
            if directory_exists == False:
                # os.makedirs(data_dir + '%s_'%(uid) +'/' + 'static_analysis/' +'Speckle_movie/')
                os.makedirs(data_dir + '%s_'%(uid) +'/' + 'static_analysis/')
#             fp = '/home/pmyint/' + '%s_'%(uid) +'/' +'Detector_image_' + str(n[0])  + '_to_' + str(n[-1]) + '_'+ now + '.pdf'
            # fp = data_dir + '%s_'%(uid) +'/' + 'static_analysis/' +'Speckle_movie/' + str(movieframe) + '.png'
            fp = data_dir + '%s_'%(uid) +'/' + 'static_analysis/' + 'Detector_image_' + str(n[0])  + '_to_' + str(n[-1]) + '_'+ now + '.pdf'
        
        plt.savefig(fp,bbox_inches='tight') # 
        
    plt.show()
    

def convert_pixel_to_q(x,y):#,ccdx,ccdz,x0,y0,ccdx0,ccdz0,d,Energy,alpha_i):
    """Notice that x comes first here. sorry for inconsistency. normally Y is taken first because of 
    the way data is sliced. but for computing I would like to keep things in x and y order"""
    Psi = ((ccdx0 - ccdx)*(1E-3) + (x - x0)*(75E-6)) / (d*1E-3)
    alpha_f = ((ccdz - ccdz0)*(1E-3) + (y - y0)*(75E-6)) / (d*1E-3)
    # print('x0,y0:',x0,y0)
    # print('Psi:',Psi)
    # print('alpha_f:',alpha_f)
    # print('alpha_i:',alpha_i)
    
    h = 6.62607 * 1E-34
    c = 3E8
    lambda_ = (h*c)/Energy
    # print('Photon Energy:',Energy)
    # print('lambda_:',lambda_)
    # print('np.sin(alpha_f):',np.sin(alpha_f))
    # print('sin(alpha_f)+sin(alpha_i):',(np.sin(alpha_f)+np.sin(alpha_i)))
    q_x = ((2*np.pi)/lambda_)*(np.cos(alpha_f)*np.cos(Psi)-np.cos(alpha_i))
    q_y = ((2*np.pi)/lambda_)*(np.cos(alpha_f)*np.sin(Psi))
    q_z = ((2*np.pi)/lambda_)*(np.sin(alpha_f))#+ omitted  selecting qz = 0 at incident beam also sin i + sin f = sin if in small angle
    # q_z = ((2*np.pi)/lambda_)*(np.sin(alpha_f)+np.sin(alpha_i))#+ omitted  selecting qz = 0 at incident beam also sin i + sin f = sin if in small angle
    
    
    #fix the alpha_f since now you have to count pixels from the plane of sample. not from incident beam
    alpha_f = (((ccdz - ccdz0)*(1E-3) + (y - y0)*(75E-6)) / (d*1E-3)) - alpha_i
    
    #to calculate qprime
    if alpha_f < alpha_c:
        alpha_f_prime = 0
    else:
        alpha_f_prime = np.sqrt(alpha_f**2-alpha_c**2)
    alpha_i_prime = np.sqrt(alpha_i**2-alpha_c**2)
    
    #calcuate qprime
    qx_prime = ((2*np.pi)/lambda_)*(np.cos(alpha_f_prime)*np.cos(Psi)-np.cos(alpha_i))
    qy_prime = ((2*np.pi)/lambda_)*(np.cos(alpha_f_prime)*np.sin(Psi))
    qz_prime = ((2*np.pi)/lambda_)*(np.sin(alpha_f_prime) + np.sin(alpha_i_prime)) #np.sin(alpha_i)+ omitted  selecting qz = 0 at incident beam
    
#     print(alpha_f_prime,alpha_f )
    
    #convert m^-1 to nm^-1
    q_x,q_y,q_z,qx_prime,qy_prime,qz_prime = q_x*1E-9,q_y*1E-9,q_z*1E-9, qx_prime*1E-9,qy_prime*1E-9,qz_prime*1E-9
    #calculate q magnitude
    q = (q_x**2+q_y**2+q_z**2)**(0.5)
    
    return(q_x,q_y,q_z,q,alpha_f,qx_prime,qy_prime,qz_prime) 

############################################################################################################
########   xxxxxxxxxxxxxxxxxxxxxxxxxxxxx  q calculation end   xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx ############
############################################################################################################


############################################################################################################
############################################################################################################
############################Simple Intensity Retriaval codes below #########################################
############################################################################################################

def get_intensity_for_pixel_box(yslicestart,ysliceend,xslicestart,xsliceend,startframe,endframe):
    """
    simple code to get I vs t for a known pixel ROI
    """
    Is=np.zeros((endframe-startframe-len(bad_frame_list_correct),2))
    pos = 0
    print(bad_frame_list_correct)

    # for i in tqdm(np.delete(range(startframe,endframe),bad_frame_list_correct-6)):
    for i in tqdm(np.delete(range(startframe,endframe),bad_frame_list_correct)):
    # for i in tqdm(range(startframe,endframe)):
        img = FD.rdframe(i)#imgsa[i]#DD.FD.rdframe(i)
        Is[pos,0] = pos*datatakingtime #labelling time since it will be useful for fitting with log later .. use either i or pos here
        # Is[pos,1] = (np.sum(img[yslicestart:ysliceend,xslicestart:xsliceend]))/((ysliceend-yslicestart)*(xsliceend-xslicestart))
        Is[pos,1] = np.sum(img[yslicestart:ysliceend,xslicestart:xsliceend])
        pos += 1
    return(Is)

def plot_intensity_for_pixel_box(Is):
    """
    simple code to plot I vs t for a known pixel ROI
    """
    plt.figure()
    plt.scatter(Is[:,0], Is[:,1], color = 'black', marker = '.', label='Data')
    plt.ylabel('Intensity [A.U.]')
    plt.xlabel('Time [s]')
    plt.legend(loc='best')
    plt.show()

def plot_intensity_adv_for_pixel_box(Is,yslicestart,ysliceend,xslicestart,xsliceend,startframe,endframe):
    """
    same as plot_intensity_for_pixel_box but can label things and save the output plot 
    plots the intensity that is given, plots the fitted function, save the image to the folder
    """
    plt.figure()
    plt.scatter(Is[:,0], Is[:,1], color = 'black', marker = '.', label='Data')
    plt.ylabel('Intensity [A.U.]')
    plt.xlabel('Time [s]')
    plt.legend(loc='best')
    plt.suptitle(' \n yslicestart = {0}'.format(yslicestart) + 
                 ' \n ysliceend = {0}'.format(ysliceend) + 
                 ' \n xslicestart = {0}'.format(xslicestart) + 
                 ' \n xsliceend = {0}'.format(xsliceend) + 
                 ' \n startframe = {0}'.format(startframe) + 
                 ' endframe = {0}'.format(endframe) , fontsize=8)
    
    plt.show()
    plt.savefig(' yslicestart = {0}'.format(yslicestart) + 
                 ' ysliceend = {0}'.format(ysliceend) + 
                 ' xslicestart = {0}'.format(xslicestart) + 
                 ' xsliceend = {0}'.format(xsliceend) + 
                 ' startframe = {0}'.format(startframe) + 
                 ' endframe = {0}'.format(endframe))

def exponential_function(x, a, b, c):
    """
    used by functions for fitting R, b is R here. 
    """
    return a * np.exp(2*b*x) + c

def Residual_expfun(x, t, y):
    """
    used for soft L1 fits.. this computs residuals 
    """
    return x[2] + x[0] * np.exp(2* x[1] * t) - y

def plot_intensity_andfit_for_pixel_box(Is,yslicestart,ysliceend,xslicestart,xsliceend,startframe,endframe,fitsign):
    """
    plots the intensity that is given, plots the fitted function, save the image to the folder
    
    make sure to change the p0 guess when appropriate
    """
    try:
        params, params_covariance = optimize.curve_fit(exponential_function, Is[:,0], Is[:,1], p0=[1.3, fitsign*0.04,0.1]) 
    except RuntimeError:
        params, params_covariance = optimize.curve_fit(exponential_function, Is[:,0], Is[:,1], p0=[1.3, fitsign*(-1)*0.04,0.1]) 
    plt.figure()
    plt.scatter(Is[:,0], Is[:,1], color = 'black', marker = '.', label='Data')
    plt.plot(Is[:,0], exponential_function(Is[:,0], params[0], params[1],params[2]),label='Fitted function')
    plt.ylabel('Intensity [A.U.]')
    plt.xlabel('Time [s]')
    plt.legend(loc='best')
    plt.suptitle('parameters for a*exp(2*b*x)+c are {0}'.format(params) + ' \n yslicestart = {0}'.format(yslicestart) + 
                 ' \n ysliceend = {0}'.format(ysliceend) + 
                 ' \n xslicestart = {0}'.format(xslicestart) + 
                 ' \n xsliceend = {0}'.format(xsliceend) + 
                 ' \n startframe = {0}'.format(startframe) + 
                 ' endframe = {0}'.format(endframe) , fontsize=8)
    
    plt.show()
    plt.savefig(' yslicestart = {0}'.format(yslicestart) + 
                 ' ysliceend = {0}'.format(ysliceend) + 
                 ' xslicestart = {0}'.format(xslicestart) + 
                 ' xsliceend = {0}'.format(xsliceend) + 
                 ' startframe = {0}'.format(startframe) + 
                 ' endframe = {0}'.format(endframe))

############################################################################################################
########   xxxxxxxxxxxxxxxxxxxxxxxx I Vs t retriving codes  START    xxxxxxxxxxxxxxxxxxxxxxxxx ############
############################################################################################################
def read_and_plot_intensity_pixel(yslicestart,ysliceend,xslicestart,xsliceend,startframe,endframe):
    Is = get_intensity_for_pixel_box(yslicestart,ysliceend,xslicestart,xsliceend,startframe,endframe)
    plot_intensity_for_pixel_box(Is)
    
def read_and_plot_fit_intensity_pixel(yslicestart,ysliceend,xslicestart,xsliceend,startframe,endframe):
    Is = get_intensity_for_pixel_box(yslicestart,ysliceend,xslicestart,xsliceend,startframe,endframe)
    plot_intensity_andfit_for_pixel_box(Is,yslicestart,ysliceend,xslicestart,xsliceend,startframe,endframe,fitsign)
    
def read_and_plot_fit_intensity_along_q_parallel(yslicestart,ysliceend,xslicestart,xsliceend,delx,startframe,endframe,fitsign):
    loop = np.arange(xslicestart,xsliceend,delx)
    Rs = np.zeros((len(loop),2))
    pos = 0
    for i in tqdm(loop):
        Is = get_intensity_for_pixel_box(yslicestart,ysliceend,i,i+delx,startframe,endframe)
        plot_intensity_andfit_for_pixel_box(Is,yslicestart,ysliceend,i,i+delx,startframe,endframe,fitsign)

def read_and_plot_intensity_along_q_parallel(yslicestart,ysliceend,xslicestart,xsliceend,delx,startframe,endframe):
    loop = np.arange(xslicestart,xsliceend,delx)
    Rs = np.zeros((len(loop),2))
    pos = 0
    for i in tqdm(loop):
        Is = get_intensity_for_pixel_box(yslicestart,ysliceend,i,i+delx,startframe,endframe)
        plot_intensity_adv_for_pixel_box(Is,yslicestart,ysliceend,i,i+delx,startframe,endframe)
    
############################################################################################################
########   xxxxxxxxxxxxxxxxxx I Vs t retriving codes  END    xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx ############
############################################################################################################


############################################################################################################
########   xxxxxxxxxxxxxxxxxx Amplification Factor retriving codes  START    xxxxxxxxxxxxxxxxxxx ############
############################################################################################################

##############Different version of advanced I vs t starts##################

def visualize_expfunc_for_intensity_vs_time_along_q_parallel(yslicestart,ysliceend,xslicestart,xsliceend,delx,startframe,endframe, p0_values = [1.3,0.04,0.1], q_number = 0, interpolate=False, Structure_factor_correction = 1, robust_fit = False, save = 0, filetimestamp = True, ylim = [], xlim = [], sg = False, box_size = 59, polynomial_order = 1):
    '''
    Old version, kept for the compatibility of the old pipeline.
    Not using anymore since major update of pipeline SAXS_v2.1
    
    Although the function is called visualize expfunc, it doesn't serve this function anymore.
    Now this function serves as visualizing any modification/adjust/correction/.../raw of I vs t data 
    and return the modified or unmodified I vs t data as an array for finding the p0_values for the fitting next.
    '''
    
    print(bad_frame_list_correct)

    
    import scipy as sp
    from scipy.optimize import least_squares
    
    
    loop = np.arange(xslicestart,xsliceend,delx)
    Is=np.zeros((len(loop),endframe-startframe-len(bad_frame_list_correct),2))
    pos = 0
    y_avg = (ysliceend-yslicestart)//2
    
    
    if bad_frame_list_correct.any():
        # for i in tqdm(np.delete(range(startframe,endframe),bad_frame_list_correct-6)):
        for i in tqdm(np.delete(range(startframe,endframe),bad_frame_list_correct)):
        # for i in tqdm(range(startframe,startframe+3)): #for test
            image = FD.rdframe(i)
    
            for j in range(len(loop)):
                Is[j,pos,0] = pos*datatakingtime #labelling time since it will be useful for fitting with log later .. use either i or pos here
                Is[j,pos,1] = Structure_factor_correction*(np.sum(image[yslicestart:ysliceend,loop[j]:loop[j]+delx]))
                
            pos += 1
    else:
        for i in tqdm(range(startframe,endframe)):
            image = FD.rdframe(i)
    
            for j in range(len(loop)):
                Is[j,pos,0] = pos*datatakingtime #labelling time since it will be useful for fitting with log later .. use either i or pos here
                Is[j,pos,1] = Structure_factor_correction*(np.sum(image[yslicestart:ysliceend,loop[j]:loop[j]+delx]))
                
            pos += 1
        
        
    if sg:
        for i in range(len(loop)):
            Is[i,:,1] = sg1(Is[i,:,1], window_length = box_size, polyorder = polynomial_order)
        
    plt.figure()
    plt.scatter(Is[q_number,:,0], Is[q_number,:,1], marker = '.', label=r'Intensity at $q_{//}$ in the unit of pixel = %s' %q_number*delx) 
    plt.plot(Is[q_number,:,0], exponential_function(Is[q_number,:,0],p0_values[0],p0_values[1],p0_values[2]),label = 'Fitted function')
    plt.ylabel('Intensity [A.U.]')
    plt.xlabel('Time [s]')
    plt.show()
    
    # Is_test = []
    # Is_test = np.float64(Is_test)
    # Is_test = exponential_function(Is[q_number,:,0],p0_values[0],p0_values[1],p0_values[2])
    # print(Is[q_number,:,0])
    # print(p0_values[0])
    # print(Is_test)
    # print (loop)
    
    for i in tqdm(range(len(loop))):
        plt.figure(figsize=(13,4))
        if ylim:
            plt.ylim(ylim[0],ylim[1])
        if xlim:
            plt.xlim(xlim[0],xlim[1])
        plt.scatter(Is[i,:,0], Is[i,:,1], marker = '.', label=r'Intensity at $q_{//}$ in the unit of pixel = %s' %i*delx) 
        
        plt.ylabel('Intensity [A.U.]')
        plt.xlabel('Time [s]')
        plt.title('$q_{//}$:' + np.str_(np.round(convert_pixel_to_q(loop[i],y_avg)[1],decimals=2)))
        
        if save == 1:
            if filetimestamp == True:
                # current date and time
                now = datetime.now()
                # timestamp = datetime.timestamp(now)
                now = np.str_(now)
                now = now.replace('-','')
                now = now.replace(':','')
                now = now.replace(' ','')
                index = now.index('.')
                now = now[:index]
            else:
                now = ''

            print('Saving in respective folder.')

            directory_exists = os.path.isdir(data_dir + '/I_vs_t/' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) + '/')
            if directory_exists == False:
                os.makedirs(data_dir + '/I_vs_t/' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) + '/')

            fp = data_dir + '/I_vs_t/' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) + '/I_vs_t_q=%s'%(np.str_(np.round(convert_pixel_to_q(loop[i],y_avg)[1],decimals=2))) + '_' + now + '.png'

            plt.savefig(fp,bbox_inches='tight', transparent=True) #
        
        plt.show()

#     for i in tqdm(range(len(loop))):
#         plt.figure()
#         plt.scatter(Is[i,:,0], Is[i,:,1], marker = '.', label=r'Intensity at $q_{//}$ in the unit of pixel = %s' %i*delx) 
        
#         plt.ylabel('Intensity [A.U.]')
#         plt.xlabel('Time [s]')
#         plt.title('$q_{//}$ slice number:' + np.str_(i))
#         plt.show()
        
        
        
        
    
    # plt.figure()
    # plt.plot(Is[q_number,:,0], exponential_function(Is[q_number,:,0],p0_values[0],p0_values[1],p0_values[2]),label = 'Fitted function')
    # plt.ylabel('Intensity [A.U.]')
    # plt.xlabel('Time [s]')
    # plt.show()
    
    return(Is)

##For showing I vs frame
def visualize_intensity_vs_frame_num_along_q_parallel(yslicestart,ysliceend,xslicestart,xsliceend,delx,startframe,endframe, p0_values = [1.3,0.04,0.1], q_number = 0, interpolate=False, Structure_factor_correction = 1, robust_fit = False, save = 0, filetimestamp = True, ylim = [], xlim = [], sg = False, box_size = 59, polynomial_order = 1, ion_flux_p0_values = [0.67301054, -0.0014, 1.77E12]):
    '''
    Now this function serves as visualizing any modification/adjust/correction/.../raw of I vs frame # data 
    and return the modified or unmodified I vs t data as an array for finding the p0_values for the fitting next.
    '''
    print(bad_frame_list_correct)
    
    import scipy as sp
    from scipy.optimize import least_squares
    
    
    loop = np.arange(xslicestart,xsliceend,delx)
    Is=np.zeros((len(loop),endframe-startframe-len(bad_frame_list_correct),2))
    pos = 0
    y_avg = (ysliceend-yslicestart)//2
    
    
    if bad_frame_list_correct.any():
        for i in tqdm(np.delete(range(startframe,endframe),bad_frame_list_correct)):
        # for i in tqdm(range(startframe,startframe+3)): #for test
            image = FD.rdframe(i)
    
            for j in range(len(loop)):
                # ion_flux = exponential_function(pos*datatakingtime, ion_flux_p0_values[0], ion_flux_p0_values[1], ion_flux_p0_values[2])
                # if pos == 0:
                #     Is[j,pos,0] = datatakingtime*ion_flux
                # Is[j,pos,0] = Is[j,pos-1,0] + datatakingtime*ion_flux #labelling time since it will be useful for fitting with log later .. use either i or pos here
                Is[j,pos,0] = i #labelling frame #, use either i or pos here
                Is[j,pos,1] = Structure_factor_correction*(np.sum(image[yslicestart:ysliceend,loop[j]:loop[j]+delx]))
                
            pos += 1
    else:
        for i in tqdm(range(startframe,endframe)):
            image = FD.rdframe(i)
    
            for j in range(len(loop)):
                Is[j,pos,0] = i #labelling frame #, use either i or pos here
                Is[j,pos,1] = Structure_factor_correction*(np.sum(image[yslicestart:ysliceend,loop[j]:loop[j]+delx]))
                
            pos += 1
        
        
    if sg:
        for i in range(len(loop)):
            Is[i,:,1] = sg1(Is[i,:,1], window_length = box_size, polyorder = polynomial_order)
        
    # plt.figure()
    # plt.scatter(Is[q_number,:,0], Is[q_number,:,1], marker = '.', label=r'Intensity at $q_{//}$ in the unit of pixel = %s' %q_number*delx) 
    # plt.plot(Is[q_number,:,0], exponential_function(Is[q_number,:,0],p0_values[0],p0_values[1],p0_values[2]),label = 'Fitted function')
    # plt.ylabel('Intensity [A.U.]')
    # plt.xlabel('Time [s]')
    # plt.show()
    
    # Is_test = []
    # Is_test = np.float64(Is_test)
    # Is_test = exponential_function(Is[q_number,:,0],p0_values[0],p0_values[1],p0_values[2])
    # print(Is[q_number,:,0])
    # print(p0_values[0])
    # print(Is_test)
    # print (loop)
    
    for i in tqdm(range(len(loop))):
        plt.figure(figsize=(13,4))
        if ylim:
            plt.ylim(ylim[0],ylim[1])
        if xlim:
            plt.xlim(xlim[0],xlim[1])
        plt.scatter(Is[i,:,0], Is[i,:,1], marker = '.', label=r'Intensity at $q_{//}$ in the unit of pixel = %s' %i*delx) 
        
        plt.ylabel('Intensity [A.U.]')
        plt.xlabel('Frame #')
        plt.title('$q_{//}$:' + np.str_(np.round(convert_pixel_to_q(loop[i],y_avg)[1],decimals=2)))
        
        if save == 1:
            if filetimestamp == True:
                # current date and time
                now = datetime.now()
                # timestamp = datetime.timestamp(now)
                now = np.str_(now)
                now = now.replace('-','')
                now = now.replace(':','')
                now = now.replace(' ','')
                index = now.index('.')
                now = now[:index]
            else:
                now = ''

            print('Saving in respective folder.')

            directory_exists = os.path.isdir(data_dir + '/I_vs_t/' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) + '/')
            if directory_exists == False:
                os.makedirs(data_dir + '/I_vs_t/' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) + '/')

            fp = data_dir + '/I_vs_t/' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) + '/I_vs_t_q=%s'%(np.str_(np.round(convert_pixel_to_q(loop[i],y_avg)[1],decimals=2))) + '_' + now + '.png'

            plt.savefig(fp,bbox_inches='tight', transparent=True) #
        
        plt.show()

#     for i in tqdm(range(len(loop))):
#         plt.figure()
#         plt.scatter(Is[i,:,0], Is[i,:,1], marker = '.', label=r'Intensity at $q_{//}$ in the unit of pixel = %s' %i*delx) 
        
#         plt.ylabel('Intensity [A.U.]')
#         plt.xlabel('Time [s]')
#         plt.title('$q_{//}$ slice number:' + np.str_(i))
#         plt.show()
        
        
        
        
    # plt.figure()
    # plt.plot(Is[q_number,:,0], exponential_function(Is[q_number,:,0],p0_values[0],p0_values[1],p0_values[2]),label = 'Fitted function')
    # plt.ylabel('Intensity [A.U.]')
    # plt.xlabel('Time [s]')
    # plt.show()
    
    return(Is)

## Try to bin frames
# ##The following filtering functions are commented out, kept for potential future use

# from scipy.signal import medfilt ##for median filter
# import pandas as pd ##for smoothing
# from scipy.fft import fft, ifft ##for low-pass filter

# ####Linear Regression (Straight Line Fit)####
# def lin_reg(data):
    
#     # Generate indices (x) and original data (y)
#     x = np.arange(len(data))  # [0, 1, 2, ..., N-1]
#     y = np.array(data)
    
#     # Fit a straight line (degree=1 for linear regression)
#     coefficients = np.polyfit(x, y, deg=1)
#     slope, intercept = coefficients
    
#     # Generate denoised straight line
#     denoised_line = intercept + slope * x
    
#     # Print equation
#     print(f"Denoised line: y = {intercept:.2f} + {slope:.2f}x")
#     return(denoised_line)

# ####Moving Average (Smoothing)####
# def mv_avg(data, window_size):
    
#     # Apply moving average with window size (e.g., 20)
#     window_size = 20
#     smoothed = pd.Series(data).rolling(window=window_size, min_periods=1).mean().values
    
#     # For edge handling, use `min_periods=1` to avoid NaN at the start
#     return(smoothed)

# ####Low-Pass Filter (Remove High-Frequency Noise)####
# def low_pass(data, cutoff):
#     # Compute FFT and remove high frequencies
#     fft_signal = fft(data)
#     freq = np.fft.fftfreq(len(data))
#     # cutoff = 0.1  # Adjust based on your data
#     fft_signal[np.abs(freq) > cutoff] = 0  # Zero out high frequencies
#     filtered = np.real(ifft(fft_signal))
#     return(filtered)

############Function for BIN Frames, works with having bad frames, still doesn't work if the bad frames are continuous
def visualize_intensity_vs_frame_num_along_q_parallel_bin(yslicestart,ysliceend,xslicestart,xsliceend,delx,startframe,endframe,bin_num=4,frame_separation=8, p0_values = [1.3,0.04,0.1], q_number = 0, interpolate=False, Structure_factor_correction = 1, robust_fit = False, save = 0, filetimestamp = True, ylim = [], xlim = [], sg = False, box_size = 59, polynomial_order = 1, median=False, window_size=3, ion_flux_p0_values = [0.67301054, -0.0014, 1.77E12],linear_reg=False,smooth=False,win_smooth=20,low_p_filter=False,cutoff=0.1):
    '''
    Now this function serves as visualizing any modification/adjust/correction/.../raw of I vs frame # data, with bin and optional sg filter
    if bin# = 0, frame_separation=1, then it is the actual raw I vs frame#
    and return the modified or unmodified I vs t data as an array for finding the p0_values for the fitting next.
    The median, fft, linear regression, ... (except sg) filters and ion flux correction are offline in this function.
    '''
    
    print(bad_frame_list_correct)
    
    import scipy as sp
    from scipy.optimize import least_squares
    
    
    loop = np.arange(xslicestart,xsliceend,delx)
    if frame_separation == 1:
        Is=np.zeros((len(loop),endframe-startframe-len(bad_frame_list_correct),2))
    else:
        Is=np.zeros((len(loop),len(np.arange(startframe,endframe,frame_separation)),2)) ##for bin frames, have chances running into problems with bad frames
        
    pos = 0
    y_avg = (ysliceend-yslicestart)//2
    # bin_num = 4
    # frame_separation = 8
    # startframe = 10
    
    ####Old version####
    # if bad_frame_list_correct.any():
    #     for i in tqdm(np.delete(range(startframe,endframe),bad_frame_list_correct)):
        
    #         image = FD.rdframe(i)
    
    #         for j in range(len(loop)):
    #             ion_flux = exponential_function(pos*datatakingtime, ion_flux_p0_values[0], ion_flux_p0_values[1], ion_flux_p0_values[2])
    #             if pos == 0:
    #                 Is[j,pos,0] = datatakingtime*ion_flux
    #             # Is[j,pos,0] = Is[j,pos-1,0] + datatakingtime*ion_flux #labelling time since it will be useful for fitting with log later .. use either i or pos here
    #             Is[j,pos,0] = pos*datatakingtime #labelling time since it will be useful for fitting with log later .. use either i or pos here
    #             Is[j,pos,1] = Structure_factor_correction*(np.sum(image[yslicestart:ysliceend,loop[j]:loop[j]+delx]))
                
    #         pos += 1
    # else:
    #     print(np.arange(startframe,endframe,frame_separation))
    #     for i in tqdm(np.arange(startframe,endframe,frame_separation)):
    #         image = FD.rdframe(i)
    #         for k in range(bin_num):
    #             image+=FD.rdframe(i+k-bin_num//2)
    
    #         for j in range(len(loop)):
    #             Is[j,pos,0] = i*datatakingtime #labelling time since it will be useful for fitting with log later .. use either i or pos here
    #             Is[j,pos,1] = Structure_factor_correction*(np.sum(image[yslicestart:ysliceend,loop[j]:loop[j]+delx]))
                
    #         pos += 1

    ####New version####
    for i in tqdm(np.arange(startframe,endframe,frame_separation)):
        image = FD.rdframe(i)
        if i in bad_frame_list_correct:
            continue  # Skip iteration
        else:
            for k in range(bin_num):
                if i+k-bin_num//2 in bad_frame_list_correct:
                    if k < bin_num//2:
                        image+=FD.rdframe(i+k-bin_num//2-1)
                    else:
                        image+=FD.rdframe(i+k-bin_num//2+1)
                else:
                    image+=FD.rdframe(i+k-bin_num//2)
    
            for j in range(len(loop)):
                # Is[j,pos,0] = i*datatakingtime #labelling time since it will be useful for fitting with log later .. use either i or pos here
                Is[j,pos,0] = i #labelling time since it will be useful for fitting with log later .. use either i or pos here
                Is[j,pos,1] = Structure_factor_correction*(np.sum(image[yslicestart:ysliceend,loop[j]:loop[j]+delx]))
                
            pos += 1
        
        

    # if median:
    #     for i in range(len(loop)):
    #         Is[i,:,1] = medfilt(Is[i,:,1], kernel_size=window_size)
    # if linear_reg:
    #     for i in range(len(loop)):
    #         Is[i,:,1] = lin_reg(Is[i,:,1])
    # if smooth:
    #     for i in range(len(loop)):
    #         Is[i,:,1] = mv_avg(Is[i,:,1], win_smooth)
    # if low_p_filter:
    #     for i in range(len(loop)):
    #         Is[i,:,1] = low_pass(Is[i,:,1], cutoff)
    if sg:
        for i in range(len(loop)):
            Is[i,:,1] = sg1(Is[i,:,1], window_length = box_size, polyorder = polynomial_order)

    # np.savetxt('outfile.txt',Is[0,:,1])
        
    # plt.figure()
    # plt.scatter(Is[q_number,:,0], Is[q_number,:,1], marker = '.', label=r'Intensity at $q_{//}$ in the unit of pixel = %s' %q_number*delx) 
    # plt.plot(Is[q_number,:,0], exponential_function(Is[q_number,:,0],p0_values[0],p0_values[1],p0_values[2]),label = 'Fitted function')
    # plt.ylabel('Intensity [A.U.]')
    # plt.xlabel('Time [s]')
    # plt.show()
    
    # Is_test = []
    # Is_test = np.float64(Is_test)
    # Is_test = exponential_function(Is[q_number,:,0],p0_values[0],p0_values[1],p0_values[2])
    # print(Is[q_number,:,0])
    # print(p0_values[0])
    # print(Is_test)
    # print (loop)
    
    for i in tqdm(range(len(loop))):
        plt.figure(figsize=(13,4))
        if ylim:
            plt.ylim(ylim[0],ylim[1])
        if xlim:
            plt.xlim(xlim[0],xlim[1])
        plt.scatter(Is[i,:,0], Is[i,:,1], marker = '.', label=r'Intensity at $q_{//}$ in the unit of pixel = %s' %i*delx) 
        # print(Is[i,-1,0])
        
        plt.ylabel('Intensity [A.U.]')
        plt.xlabel('Frame #')
        plt.title('$q_{//}$: ' + np.str_(np.round(convert_pixel_to_q(loop[i],y_avg)[1],decimals=2)) + 'nm$^{-1}$')
        
        if save == 1:
            if filetimestamp == True:
                # current date and time
                now = datetime.now()
                # timestamp = datetime.timestamp(now)
                now = np.str_(now)
                now = now.replace('-','')
                now = now.replace(':','')
                now = now.replace(' ','')
                index = now.index('.')
                now = now[:index]
            else:
                now = ''

            print('Saving in respective folder.')

            directory_exists = os.path.isdir(data_dir + '/I_vs_t/' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) + '/')
            if directory_exists == False:
                os.makedirs(data_dir + '/I_vs_t/' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) + '/')

            fp = data_dir + '/I_vs_t/' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) + '/I_vs_t_q=%s'%(np.str_(np.round(convert_pixel_to_q(loop[i],y_avg)[1],decimals=2))) + '_' + now + '.png'

            plt.savefig(fp,bbox_inches='tight', transparent=True) #
        
        plt.show()

#     for i in tqdm(range(len(loop))):
#         plt.figure()
#         plt.scatter(Is[i,:,0], Is[i,:,1], marker = '.', label=r'Intensity at $q_{//}$ in the unit of pixel = %s' %i*delx) 
        
#         plt.ylabel('Intensity [A.U.]')
#         plt.xlabel('Time [s]')
#         plt.title('$q_{//}$ slice number:' + np.str_(i))
#         plt.show()
        
        
        
        
    
    # plt.figure()
    # plt.plot(Is[q_number,:,0], exponential_function(Is[q_number,:,0],p0_values[0],p0_values[1],p0_values[2]),label = 'Fitted function')
    # plt.ylabel('Intensity [A.U.]')
    # plt.xlabel('Time [s]')
    # plt.show()
    
    return(Is)

## I vs ion fluence, with a constatn ion flux correction
def visualize_intensity_vs_fluence_along_q_parallel_constant_flux_bin(yslicestart,ysliceend,xslicestart,xsliceend,delx,startframe,endframe,ion_flux_constant, bin_num=4,frame_separation=8, p0_values = [1.3,0.04,0.1], q_number = 0, interpolate=False, Structure_factor_correction = 1, robust_fit = False, save = 0, filetimestamp = True, ylim = [], xlim = [], sg = False, box_size = 59, polynomial_order = 1, ion_flux_p0_values = [0.67301054, -0.0014, 1.77E12]):
    '''
    Now this function serves as visualizing any modification/adjust/correction/.../raw of I vs ion fluence data, with bin and optional sg filter
    The I vs t is converted to I vs ion fluence with a constant ion flux value
    The ion flux as an exp. function has been commented out, but it works itself, keep it for potential future use.
    and return the modified or unmodified I vs t data as an array for finding the p0_values for the fitting next.
    '''
    print(bad_frame_list_correct)

    import scipy as sp
    from scipy.optimize import least_squares
    
    
    loop = np.arange(xslicestart,xsliceend,delx)
    if frame_separation == 1:
        Is=np.zeros((len(loop),endframe-startframe-len(bad_frame_list_correct),2))
    else:
        Is=np.zeros((len(loop),len(np.arange(startframe,endframe,frame_separation)),2)) ##for bin frames, have chances running into problems with bad frames
    pos = 0
    y_avg = (ysliceend-yslicestart)//2
    
    # ####Old version####
    # if bad_frame_list_correct.any():
    #     for i in tqdm(np.delete(range(startframe,endframe),bad_frame_list_correct)):
    #     # for i in tqdm(range(startframe,startframe+3)): #for test
    #         image = FD.rdframe(i)
    
    #         for j in range(len(loop)):
    #             # ion_flux = exponential_function(pos*datatakingtime, ion_flux_p0_values[0], ion_flux_p0_values[1], ion_flux_p0_values[2])
    #             ion_flux = ion_flux_constant
    #             if pos == 0:
    #                 Is[j,pos,0] = datatakingtime*ion_flux
    #             Is[j,pos,0] = Is[j,pos-1,0] + datatakingtime*ion_flux #labelling time since it will be useful for fitting with log later .. use either i or pos here
    #             # Is[j,pos,0] = pos*datatakingtime #labelling time since it will be useful for fitting with log later .. use either i or pos here
    #             Is[j,pos,1] = Structure_factor_correction*(np.sum(image[yslicestart:ysliceend,loop[j]:loop[j]+delx]))
                
    #         pos += 1
    # else:
    #     for i in tqdm(range(startframe,endframe)):
    #         image = FD.rdframe(i)
    
    #         for j in range(len(loop)):
    #             # ion_flux = exponential_function(pos*datatakingtime, ion_flux_p0_values[0], ion_flux_p0_values[1], ion_flux_p0_values[2])
    #             ion_flux = ion_flux_constant
    #             if pos == 0:
    #                 Is[j,pos,0] = datatakingtime*ion_flux
    #             Is[j,pos,0] = Is[j,pos-1,0] + datatakingtime*ion_flux #labelling time since it will be useful for fitting with log later .. use either i or pos here
    #             # Is[j,pos,0] = pos*datatakingtime #labelling time since it will be useful for fitting with log later .. use either i or pos here
    #             Is[j,pos,1] = Structure_factor_correction*(np.sum(image[yslicestart:ysliceend,loop[j]:loop[j]+delx]))
                
    #         pos += 1

    ####New version####
    for i in tqdm(np.arange(startframe,endframe,frame_separation)):
        image = FD.rdframe(i)
        if i in bad_frame_list_correct:
            continue  # Skip iteration
        else:
            for k in range(bin_num):
                if i+k-bin_num//2 in bad_frame_list_correct:
                    if k < bin_num//2:
                        image+=FD.rdframe(i+k-bin_num//2-1)
                    else:
                        image+=FD.rdframe(i+k-bin_num//2+1)
                else:
                    image+=FD.rdframe(i+k-bin_num//2)
    
            for j in range(len(loop)):
                # ion_flux = exponential_function(pos*datatakingtime, ion_flux_p0_values[0], ion_flux_p0_values[1], ion_flux_p0_values[2])
                ion_flux = ion_flux_constant
                if pos == 0:
                    Is[j,pos,0] = datatakingtime*ion_flux
                Is[j,pos,0] = Is[j,pos-1,0] + frame_separation*datatakingtime*ion_flux #labelling time since it will be useful for fitting with log later .. use either i or pos here
                # Is[j,pos,0] = i*datatakingtime #labelling time since it will be useful for fitting with log later .. use either i or pos here ## for actual time
                # Is[j,pos,0] = i #labelling time since it will be useful for fitting with log later .. use either i or pos here ## for frame #
                Is[j,pos,1] = Structure_factor_correction*(np.sum(image[yslicestart:ysliceend,loop[j]:loop[j]+delx]))
                
            pos += 1
        
        
    if sg:
        for i in range(len(loop)):
            Is[i,:,1] = sg1(Is[i,:,1], window_length = box_size, polyorder = polynomial_order)
        
    # plt.figure()
    # plt.scatter(Is[q_number,:,0], Is[q_number,:,1], marker = '.', label=r'Intensity at $q_{//}$ in the unit of pixel = %s' %q_number*delx) 
    # plt.plot(Is[q_number,:,0], exponential_function(Is[q_number,:,0],p0_values[0],p0_values[1],p0_values[2]),label = 'Fitted function')
    # plt.ylabel('Intensity [A.U.]')
    # plt.xlabel('Time [s]')
    # plt.show()
    
    # Is_test = []
    # Is_test = np.float64(Is_test)
    # Is_test = exponential_function(Is[q_number,:,0],p0_values[0],p0_values[1],p0_values[2])
    # print(Is[q_number,:,0])
    # print(p0_values[0])
    # print(Is_test)
    # print (loop)
    
    for i in tqdm(range(len(loop))):
        plt.figure(figsize=(13,4))
        if ylim:
            plt.ylim(ylim[0],ylim[1])
        if xlim:
            plt.xlim(xlim[0],xlim[1])
        plt.scatter(Is[i,:,0], Is[i,:,1], marker = '.', label=r'Intensity at $q_{//}$ in the unit of pixel = %s' %i*delx) 
        
        plt.ylabel('Intensity [A.U.]')
        # plt.xlabel('Time [s]')
        plt.xlabel('Fluence [ions cm$^{-2}$ s$^{-1}$]')
        plt.title('#'+ np.str_(i) +' $q_{//}$: ' + np.str_(np.round(convert_pixel_to_q(loop[i],y_avg)[1],decimals=2)) + ' nm$^{-1}$')
        
        if save == 1:
            if filetimestamp == True:
                # current date and time
                now = datetime.now()
                # timestamp = datetime.timestamp(now)
                now = np.str_(now)
                now = now.replace('-','')
                now = now.replace(':','')
                now = now.replace(' ','')
                index = now.index('.')
                now = now[:index]
            else:
                now = ''

            print('Saving in respective folder.')

            directory_exists = os.path.isdir(data_dir + '/I_vs_t/' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) + '/')
            if directory_exists == False:
                os.makedirs(data_dir + '/I_vs_t/' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) + '/')

            fp = data_dir + '/I_vs_t/' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) + '/I_vs_t_q=%s'%(np.str_(np.round(convert_pixel_to_q(loop[i],y_avg)[1],decimals=2))) + '_' + now + '.png'

            plt.savefig(fp,bbox_inches='tight', transparent=True) #
        
        plt.show()

#     for i in tqdm(range(len(loop))):
#         plt.figure()
#         plt.scatter(Is[i,:,0], Is[i,:,1], marker = '.', label=r'Intensity at $q_{//}$ in the unit of pixel = %s' %i*delx) 
        
#         plt.ylabel('Intensity [A.U.]')
#         plt.xlabel('Time [s]')
#         plt.title('$q_{//}$ slice number:' + np.str_(i))
#         plt.show()
        
        
        
        
    
    # plt.figure()
    # plt.plot(Is[q_number,:,0], exponential_function(Is[q_number,:,0],p0_values[0],p0_values[1],p0_values[2]),label = 'Fitted function')
    # plt.ylabel('Intensity [A.U.]')
    # plt.xlabel('Time [s]')
    # plt.show()
    
    return(Is)

##############Different version of advanced I vs t ends##################


def chi_squared_reduced(data, model, sigma, dof=None):
    """
    Calculate the reduced chi-squared value for a fit.

    If no dof is given, returns the chi-squared (non-reduced) value.

    Parameters
    ----------
    data : array_like
        The observed data.
    model : array_like
        The model data.
    sigma : array_like
        The uncertainty in the data.
    dof : int
        Degrees of freedom (len(data) - # of free parameters).
    """
    sq_residual = (data - model)**2
    chi_sq = np.sum(sq_residual / (sigma**2))
    if dof is None:
        return chi_sq
    else:
        nu = len(data) - dof
        return chi_sq / nu


## V0 version of R extraction
# def read_and_get_R_along_q_parallel(yslicestart,ysliceend,xslicestart,xsliceend,delx,startframe,endframe, p0_values = [1.3,0.04,0.1], interpolate=False, Structure_factor_correction = 1, robust_fit = False, save = 0, filetimestamp = True, sg = False, box_size = 59, polynomial_order = 1, fit_param_reset_number = 0, custom_fit_param_reset = False, p0_values_custom = [1.3,0.04,0.1]):
#     """
#      interpolating the modular gaps may yield better results
     
#      this is a code where the R values are extracted by first plotting I vs t. here I vs t is for the same time frame for all wavenumbers
     
#      in this:
#      You will be able to get not only R, but also other fitting parameters. 
#      it will save the final results as numpy files
    
#     """
#     #define an empty list for params, params-std and chi. those will correspond to R. the outputs will have the same data structure as the read_and_get_R_along_q_parallel_chi_optimized
#     import scipy as sp
#     from scipy.optimize import least_squares
    
    
#     loop = np.arange(xslicestart,xsliceend,delx)
#     Is=np.zeros((len(loop),endframe-startframe-len(bad_frame_list_correct),2))
#     pos = 0
#     y_avg = (ysliceend-yslicestart)//2

#     if bad_frame_list_correct.any():
#         # for i in tqdm(np.delete(range(startframe,endframe),bad_frame_list_correct-6)):
#         for i in tqdm(np.delete(range(startframe,endframe),bad_frame_list_correct)):
#         # for i in tqdm(range(startframe,endframe)):
#             img = FD.rdframe(i)#imgsa[i]#DD.FD.rdframe(i)
            
#             #interpolate the gaps
#             if interpolate:
#                 import pandas
#                 df = pandas.DataFrame(img)
#                 mask_df = pandas.DataFrame(mask)
#                 mask_df = mask_df.replace(0,np.nan)
#                 df = df*mask_df
#                 df = df.interpolate(method='linear', limit_direction='forward', limit = 15, axis=1) #along x
#                 df = df.interpolate(method='linear', limit_direction='backward', axis=0) #along y
#                 df = df.replace(np.nan,0)
#                 img = df.values
            
#             for j in range(len(loop)):
#                 Is[j,pos,0] = pos*datatakingtime #labelling time since it will be useful for fitting with log later .. use either i or pos here
#                 Is[j,pos,1] = Structure_factor_correction*(np.sum(img[yslicestart:ysliceend,loop[j]:loop[j]+delx]))#/((ysliceend-yslicestart)*((loop[j]+delx)-loop[j]))
#             pos += 1
#     else:
#         for i in tqdm(range(startframe,endframe)):
#             img = FD.rdframe(i)#imgsa[i]#DD.FD.rdframe(i)
            
#             #interpolate the gaps
#             if interpolate:
#                 import pandas
#                 df = pandas.DataFrame(img)
#                 mask_df = pandas.DataFrame(mask)
#                 mask_df = mask_df.replace(0,np.nan)
#                 df = df*mask_df
#                 df = df.interpolate(method='linear', limit_direction='forward', limit = 15, axis=1) #along x
#                 df = df.interpolate(method='linear', limit_direction='backward', axis=0) #along y
#                 df = df.replace(np.nan,0)
#                 img = df.values
            
#             for j in range(len(loop)):
#                 Is[j,pos,0] = pos*datatakingtime #labelling time since it will be useful for fitting with log later .. use either i or pos here
#                 Is[j,pos,1] = Structure_factor_correction*(np.sum(img[yslicestart:ysliceend,loop[j]:loop[j]+delx]))#/((ysliceend-yslicestart)*((loop[j]+delx)-loop[j]))
#             pos += 1
        
#     if sg:
#         for i in range(len(loop)):
#             Is[i,:,1] = sg1(Is[i,:,1], window_length = box_size, polyorder = polynomial_order)
            
#     Rs = np.zeros((len(loop),4))
#     qs = np.zeros((len(loop),1))
#     params_new = []
#     params_std_new = []
#     chi_new = []
#     to_delete_ = []
#     pos = 0
#     # params_init = [1.3, 0.04,0.1]
#     params_init = p0_values

# ############################################################
# #####################old version start######################
# ############################################################
# #     for i in tqdm(range(len(loop))):
# #         qs[pos,0] = convert_pixel_to_q(loop[i]+(delx)/2,(ysliceend-yslicestart)/2)[1]#(i+(delx)/2) #extract q... select the center pixel of the box to calculate q
# #         try:
# #             if robust_fit == True:
# #                 res_soft_l1 = least_squares(Residual_expfun, np.array(p0_values), loss='soft_l1', f_scale=0.8, args=(Is[i,:,0], Is[i,:,1])) #for loss choose either 'soft_l1' or 'cauchy'
# #                 params, std_deviations = [*res_soft_l1.x], [0,0] # can't compute error by fitting this way
# #             else:
# #                 params, params_covariance = optimize.curve_fit(exponential_function, Is[i,:,0], Is[i,:,1], sigma = np.sqrt(Is[i,:,1]), p0=p0_values)
# #                 std_deviations = np.sqrt(np.diag(params_covariance))
# #             Rs[pos,1] = params[1]
# #             Rs[pos,0] = convert_pixel_to_q(loop[i]+(delx)/2,(ysliceend-yslicestart)/2)[1]#(i+(delx)/2) #extract q... select the center pixel of the box to calculate q
# #             Rs[pos,2] = std_deviations[1]
            
# #             params_new.append(params)
# #             params_std_new.append(std_deviations)
# #             expected_frequences= exponential_function(Is[i,:,0], params[0], params[1], params[2])
# #             normalized_chi = (sp.stats.chisquare(Is[i,:,1], f_exp=expected_frequences)[0])/(len(Is[i,:,0])-3)
# #             chi_new.append(normalized_chi)
# # #             p0_values = params # use the previous result
            
# #             pos +=  1
# #         except RuntimeError:
# #             try:
# #                 if robust_fit == True:
# #                     res_soft_l1 = least_squares(Residual_expfun, np.array([p0_values[0], (-1)*p0_values[1],p0_values[2]]), loss='soft_l1', f_scale=0.8, args=(Is[i,:,0], Is[i,:,1])) #for loss choose either 'soft_l1' or 'cauchy'
# #                     params, std_deviations = [*res_soft_l1.x], [0,0] # can't compute error by fitting this way
# #                 else:
# #                     params, params_covariance = optimize.curve_fit(exponential_function, Is[i,:,0], Is[i,:,1], sigma = np.sqrt(Is[i,:,1]), p0=[p0_values[0], (-1)*p0_values[1],p0_values[2]])
# #                     std_deviations = np.sqrt(np.diag(params_covariance))
# #                 Rs[pos,1] = params[1]
# #                 Rs[pos,0] = convert_pixel_to_q(loop[i]+(delx)/2,(ysliceend-yslicestart)/2)[1]#(i+(delx)/2) #extract q... select the center pixel of the box to calculate q
# #                 Rs[pos,2] = std_deviations[1]
                
# #                 params_new.append(params)
# #                 params_std_new.append(std_deviations)
# #                 expected_frequences= exponential_function(Is[i,:,0], params[0], params[1], params[2])
# #                 normalized_chi = (sp.stats.chisquare(Is[i,:,1], f_exp=expected_frequences)[0])/(len(Is[i,:,0])-3)
# #                 chi_new.append(normalized_chi)
# # #                 p0_values = params # use the previous result
                
# #                 pos +=  1
# #             except RuntimeError:
# # #                 None #let's not delete the Rs so that we keep the same dimension for Rs, Is, qs
# #                 to_delete_.append(pos)
# #                 pos +=  1
# #     Is = np.delete(Is, to_delete_, 0)# delete at last to avoid interfering with the loop
# #     Rs = np.delete(Rs, to_delete_, 0)
# #     qs = np.delete(qs, to_delete_, 0)
# ############################################################
# #####################old version end########################
# ############################################################


#     ##Exponential fit start#############################################
#     for i in tqdm(range(len(loop))):
#         print(p0_values)
#         params, params_covariance = optimize.curve_fit(exponential_function, Is[i,:,0], Is[i,:,1], sigma = np.sqrt(Is[i,:,1]), p0=p0_values, maxfev=5000)
#         std_deviations = np.sqrt(np.diag(params_covariance))
#         Rs[pos,1] = params[1]
#         Rs[pos,0] = convert_pixel_to_q(loop[i]+(delx)/2,(ysliceend-yslicestart)/2)[1]#(i+(delx)/2) #extract q... select the center pixel of the box to calculate q
#         Rs[pos,2] = std_deviations[1]
            
#         params_new.append(params)
#         params_std_new.append(std_deviations)
#         expected_frequences= exponential_function(Is[i,:,0], params[0], params[1], params[2])
#         I_data = Is[i,:,1]
#         I_modeled = expected_frequences
#         I_sigma = np.sqrt(Is[i,:,1])
#         chi_sq = chi_squared_reduced(I_data, I_modeled, I_sigma)
#         print(f"chi-squared statistic = {chi_sq:1.2f}")
#         dof = 3
#         re_chi_sq = chi_squared_reduced(I_data, I_modeled, I_sigma, dof)
#         print(f"reduced chi-squared = {re_chi_sq:1.2f}")
#         chi_sq_sp = sp.stats.chisquare(I_data, np.sum(I_data)/np.sum(I_modeled)*I_modeled)
#         print(f"chi-squared scipy = {chi_sq_sp[0]:1.2f}")
#         # normalized_chi = (sp.stats.chisquare(Is[i,:,1], f_exp=expected_frequences)[0])/(len(Is[i,:,0])-3)
#         # chi_new.append(normalized_chi)
#         pos += 1
#         Rs[0,3] = yslicestart
        
#         print(i)
#         # print(params_new)
#         # print(params_new[i])

# ############################################################
# #####################for p0 reset###########################
# ############################################################
        
#         if i == fit_param_reset_number:
#             if custom_fit_param_reset:
#                 p0_values = p0_values_custom
#             else:
#                 p0_values = params_init
#         else:
#             p0_values = params_new[i]
        
#         # if i == 14:
#         #     # p0_values = [-10.96383363e+01, -0.38337995e-04,  1.94469993e+02]
#         #     p0_values = [ -10.96383363e+01, -0.38337995e-16,  1.94469993e+02]
        
# #         ##applying a new initial guess, when q changes sign start, manually picked##########
# #         if i == 8:
# #             p0_values = [200.37,-0.003, 170]
            
# #         if i == 17:
# #             p0_values = [7.37, -0.001, 38]
# #         ##end##########

# ############################################################
# ############################################################
# ############################################################
        
#         plt.figure()
#         plt.scatter(Is[i,:,0], Is[i,:,1], marker = '.', label=r'Intensity at $q_{//}$ in the unit of pixel = %s' %i*delx) 
#         plt.plot(Is[i,:,0], exponential_function(Is[i,:,0],params[0], params[1], params[2]),color = 'r', label = 'Fitted function')
#         plt.ylabel('Intensity [A.U.]')
#         plt.xlabel('Time [s]')
#         plt.title('$q_{//}$:' + np.str_(np.round(convert_pixel_to_q(loop[i],y_avg)[1],decimals=2)))
        
#         if save == 1:
#             if filetimestamp == True:
#                 # current date and time
#                 now = datetime.now()
#                 # timestamp = datetime.timestamp(now)
#                 now = np.str_(now)
#                 now = now.replace('-','')
#                 now = now.replace(':','')
#                 now = now.replace(' ','')
#                 index = now.index('.')
#                 now = now[:index]
#             else:
#                 now = ''

#             print('Saving in respective folder.')

#             directory_exists = os.path.isdir(data_dir + '%s_'%(uid) +'/' + 'static_analysis/' + '/I_vs_t/' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) + '_fits/')
#             if directory_exists == False:
#                 os.makedirs(data_dir + '%s_'%(uid) +'/' + 'static_analysis/' + '/I_vs_t/' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) + '_fits/')

#             fp = data_dir + '%s_'%(uid) +'/' + 'static_analysis/' + '/I_vs_t/' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) + '_fits/I_vs_t_q=%s'%(np.str_(np.round(convert_pixel_to_q(loop[i],y_avg)[1],decimals=2))) + '_fits_' + now + '.png'

#             plt.savefig(fp,bbox_inches='tight') #
        
#         plt.show()
    
#     ##Exponential fit end#############################################


#     #write the set parameters into your Rs
#     Rs[0,3] = yslicestart
#     Rs[1,3] = ysliceend
#     Rs[2,3] = xslicestart
#     Rs[3,3] = xsliceend
#     Rs[4,3] = delx
#     Rs[5,3] = startframe
#     Rs[6,3] = endframe
#     Rs[7,3] = interpolate*1
    
#     ##Plot R vs q// start############################
#     R_copy = Rs
#     print(R_copy)
#     to_delete = []
#     # for i in tqdm(range(int(len(R_copy[:,1])))):
#     #     # if (np.abs(R_copy[:,1][i]))/4 < np.abs(R_copy[:,2][i]): #delete those with high errors here choosing 1/3 
#     #     if (np.abs(R_copy[:,1][i]))/2 < np.abs(R_copy[:,2][i]): #delete those with high errors here choosing 1/3 
#     #         to_delete.append(i)
#     #     print(to_delete)

#     R_copy = np.delete(R_copy,to_delete,0)
#     print(R_copy)
    
#     plt.figure()
#     plt.errorbar(R_copy[:,0], R_copy[:,1]*1E3,yerr=R_copy[:,2]*1E3, color='black', fmt='.k', ecolor='lightgray', elinewidth=1, 
#                  capsize=3, label= 'R at ' + r'$q_z$ = ' + np.str_(np.round(convert_pixel_to_q(xslicestart,yslicestart+np.absolute(ysliceend-yslicestart)//2)[2],decimals=3))
#                  + r' $nm^{-1}$' )
# #     plt.ylim(-50, 40)
#     plt.ylabel(r'R($q_{y}$) $10^{-3}$ [$s^{-1}$]')
#     plt.xlabel(r'$q_{//}$ [$nm^{-1}$]')
#     plt.legend(loc='best')
    
#     if save == 1:
#         if filetimestamp == True:
#             # current date and time
#             now = datetime.now()
#             # timestamp = datetime.timestamp(now)
#             now = np.str_(now)
#             now = now.replace('-','')
#             now = now.replace(':','')
#             now = now.replace(' ','')
#             index = now.index('.')
#             now = now[:index]
#         else:
#             now = ''

#         print('Saving in respective folder.')

#         directory_exists = os.path.isdir(data_dir + '%s_'%(uid) +'/' + 'static_analysis/')
#         if directory_exists == False:
#             os.makedirs(data_dir)

#         fp = data_dir + '%s_'%(uid) +'/' + 'static_analysis/' + 'R_vs_q@qz_prime=' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) +  '_' + now + '.png'

#         plt.savefig(fp,bbox_inches='tight') #
    
#     plt.show()
#     ##Plot R vs q// end##############################
    
#     directory_exists = os.path.isdir(data_dir + '%s_'%(uid) +'/' + 'static_analysis/')
#     # ion_angle = md['ion angle'].replace(' ', '_')
#     # name = md['sample'] +'_'+ ion_angle +'_' + md['gas'] + '_'+'Energy'+  md['beam voltage']  +'_%s_'%(uid)
#     if directory_exists == False:
#         os.makedirs(data_dir + '%s_'%(uid) +'/' + 'static_analysis/')
    
    
#     # from datetime import datetime
#     # current date and time
#     now = datetime.now()
#     # timestamp = datetime.timestamp(now)
#     now = str(now)
#     now = now.replace('-','')
#     now = now.replace(':','')
#     now = now.replace(' ','')
#     index = now.index('.')
#     now = now[:index]
    
#     # fp = data_dir + '%s_'%(uid) +'/' + 'static_analysis/' + name
#     fp = data_dir + '%s_'%(uid) +'/' + 'static_analysis/'
#     np.save(fp + 'Rs_' + now, Rs)
#     np.save(fp + 'Is_' + now, Is)
#     np.save(fp + 'qs_' + now, qs)
#     np.save(fp + 'params_' + now, np.asarray(params_new))
#     np.save(fp + 'params_std_' + now, np.asarray(params_std_new))
#     np.save(fp + 'chi_' + now, np.asarray(chi_new))
#     return(Rs,Is,qs,np.asarray(params_new),np.asarray(params_std_new),np.asarray(chi_new))

# V1 version of R extraction
def read_and_get_R_along_q_parallel(yslicestart,ysliceend,xslicestart,xsliceend,delx,startframe,endframe, p0_values, interpolate=False, Structure_factor_correction = 1, robust_fit = False, save = 0, filetimestamp = True, sg = False, box_size = 59, polynomial_order = 1):
    """
     interpolating the modular gaps may yield better results
     
     this is a code where the R values are extracted by first plotting I vs t. here I vs t is for the same time frame for all wavenumbers
     
     in this:
     You will be able to get not only R, but also other fitting parameters. 
     it will save the final results as numpy files
     
     Major update:
     - p0_values has 4 items now: [params[0],params[1],params[2],q_number]
    """
    #define an empty list for params, params-std and chi. those will correspond to R. the outputs will have the same data structure as the read_and_get_R_along_q_parallel_chi_optimized
    import scipy as sp
    from scipy.optimize import least_squares
    
    
    loop = np.arange(xslicestart,xsliceend,delx)
    Is=np.zeros((len(loop),endframe-startframe-len(bad_frame_list_correct),2))
    pos = 0
    y_avg = (ysliceend-yslicestart)//2

    if bad_frame_list_correct.any():
        for i in tqdm(np.delete(range(startframe,endframe),bad_frame_list_correct)):
        # for i in tqdm(range(startframe,endframe)):
            img = FD.rdframe(i)#imgsa[i]#DD.FD.rdframe(i)
            
            #interpolate the gaps
            if interpolate:
                import pandas
                df = pandas.DataFrame(img)
                mask_df = pandas.DataFrame(mask)
                mask_df = mask_df.replace(0,np.nan)
                df = df*mask_df
                df = df.interpolate(method='linear', limit_direction='forward', limit = 15, axis=1) #along x
                df = df.interpolate(method='linear', limit_direction='backward', axis=0) #along y
                df = df.replace(np.nan,0)
                img = df.values
            
            for j in range(len(loop)):
                Is[j,pos,0] = pos*datatakingtime #labelling time since it will be useful for fitting with log later .. use either i or pos here
                Is[j,pos,1] = Structure_factor_correction*(np.sum(img[yslicestart:ysliceend,loop[j]:loop[j]+delx]))#/((ysliceend-yslicestart)*((loop[j]+delx)-loop[j]))
            pos += 1
    else:
        for i in tqdm(range(startframe,endframe)):
            img = FD.rdframe(i)#imgsa[i]#DD.FD.rdframe(i)
            
            #interpolate the gaps
            if interpolate:
                import pandas
                df = pandas.DataFrame(img)
                mask_df = pandas.DataFrame(mask)
                mask_df = mask_df.replace(0,np.nan)
                df = df*mask_df
                df = df.interpolate(method='linear', limit_direction='forward', limit = 15, axis=1) #along x
                df = df.interpolate(method='linear', limit_direction='backward', axis=0) #along y
                df = df.replace(np.nan,0)
                img = df.values
            
            for j in range(len(loop)):
                Is[j,pos,0] = pos*datatakingtime #labelling time since it will be useful for fitting with log later .. use either i or pos here
                Is[j,pos,1] = Structure_factor_correction*(np.sum(img[yslicestart:ysliceend,loop[j]:loop[j]+delx]))#/((ysliceend-yslicestart)*((loop[j]+delx)-loop[j]))
            pos += 1
        
    if sg:
        for i in range(len(loop)):
            Is[i,:,1] = sg1(Is[i,:,1], window_length = box_size, polyorder = polynomial_order)
            
    Rs = np.zeros((len(loop),4))
    qs = np.zeros((len(loop),1))
    params_new = []
    params_std_new = []
    chi_new = []
    to_delete_ = []
    pos = 0
    # params_init = [1.3, 0.04,0.1]
    params_init = p0_values

############################################################
#####################old version start######################
############################################################
#     for i in tqdm(range(len(loop))):
#         qs[pos,0] = convert_pixel_to_q(loop[i]+(delx)/2,(ysliceend-yslicestart)/2)[1]#(i+(delx)/2) #extract q... select the center pixel of the box to calculate q
#         try:
#             if robust_fit == True:
#                 res_soft_l1 = least_squares(Residual_expfun, np.array(p0_values), loss='soft_l1', f_scale=0.8, args=(Is[i,:,0], Is[i,:,1])) #for loss choose either 'soft_l1' or 'cauchy'
#                 params, std_deviations = [*res_soft_l1.x], [0,0] # can't compute error by fitting this way
#             else:
#                 params, params_covariance = optimize.curve_fit(exponential_function, Is[i,:,0], Is[i,:,1], sigma = np.sqrt(Is[i,:,1]), p0=p0_values)
#                 std_deviations = np.sqrt(np.diag(params_covariance))
#             Rs[pos,1] = params[1]
#             Rs[pos,0] = convert_pixel_to_q(loop[i]+(delx)/2,(ysliceend-yslicestart)/2)[1]#(i+(delx)/2) #extract q... select the center pixel of the box to calculate q
#             Rs[pos,2] = std_deviations[1]
            
#             params_new.append(params)
#             params_std_new.append(std_deviations)
#             expected_frequences= exponential_function(Is[i,:,0], params[0], params[1], params[2])
#             normalized_chi = (sp.stats.chisquare(Is[i,:,1], f_exp=expected_frequences)[0])/(len(Is[i,:,0])-3)
#             chi_new.append(normalized_chi)
# #             p0_values = params # use the previous result
            
#             pos +=  1
#         except RuntimeError:
#             try:
#                 if robust_fit == True:
#                     res_soft_l1 = least_squares(Residual_expfun, np.array([p0_values[0], (-1)*p0_values[1],p0_values[2]]), loss='soft_l1', f_scale=0.8, args=(Is[i,:,0], Is[i,:,1])) #for loss choose either 'soft_l1' or 'cauchy'
#                     params, std_deviations = [*res_soft_l1.x], [0,0] # can't compute error by fitting this way
#                 else:
#                     params, params_covariance = optimize.curve_fit(exponential_function, Is[i,:,0], Is[i,:,1], sigma = np.sqrt(Is[i,:,1]), p0=[p0_values[0], (-1)*p0_values[1],p0_values[2]])
#                     std_deviations = np.sqrt(np.diag(params_covariance))
#                 Rs[pos,1] = params[1]
#                 Rs[pos,0] = convert_pixel_to_q(loop[i]+(delx)/2,(ysliceend-yslicestart)/2)[1]#(i+(delx)/2) #extract q... select the center pixel of the box to calculate q
#                 Rs[pos,2] = std_deviations[1]
                
#                 params_new.append(params)
#                 params_std_new.append(std_deviations)
#                 expected_frequences= exponential_function(Is[i,:,0], params[0], params[1], params[2])
#                 normalized_chi = (sp.stats.chisquare(Is[i,:,1], f_exp=expected_frequences)[0])/(len(Is[i,:,0])-3)
#                 chi_new.append(normalized_chi)
# #                 p0_values = params # use the previous result
                
#                 pos +=  1
#             except RuntimeError:
# #                 None #let's not delete the Rs so that we keep the same dimension for Rs, Is, qs
#                 to_delete_.append(pos)
#                 pos +=  1
#     Is = np.delete(Is, to_delete_, 0)# delete at last to avoid interfering with the loop
#     Rs = np.delete(Rs, to_delete_, 0)
#     qs = np.delete(qs, to_delete_, 0)
############################################################
#####################old version end########################
############################################################


##Exponential fit start#############################################
    for i in tqdm(range(len(loop))):
############################################################
#####################for p0 reset###########################
############################################################
        # Check each row to see if its last element matches `i`
        print('i:',i)
        for row in params_init:
            if row[-1] == i:
                p0_values = row[:3]
        
#####Old version starts#####
#         if i == fit_param_reset_number:
#             if custom_fit_param_reset:
#                 p0_values = p0_values_custom
#             else:
#                 p0_values = params_init
#         else:
#             p0_values = params_new[i]
        
#         # if i == 14:
#         #     # p0_values = [-10.96383363e+01, -0.38337995e-04,  1.94469993e+02]
#         #     p0_values = [ -10.96383363e+01, -0.38337995e-16,  1.94469993e+02]
        
# #         ##applying a new initial guess, when q changes sign start, manually picked##########
# #         if i == 8:
# #             p0_values = [200.37,-0.003, 170]
            
# #         if i == 17:
# #             p0_values = [7.37, -0.001, 38]
#         ##end##########
#####Old version ends########

#####################p0 reset ends#######################################
        
        print(p0_values)
        params, params_covariance = optimize.curve_fit(exponential_function, Is[i,:,0], Is[i,:,1], sigma = np.sqrt(Is[i,:,1]), p0=p0_values, maxfev=5000)
        std_deviations = np.sqrt(np.diag(params_covariance))
        Rs[pos,1] = params[1]
        Rs[pos,0] = convert_pixel_to_q(loop[i]+(delx)/2,(ysliceend-yslicestart)/2)[1]#(i+(delx)/2) #extract q... select the center pixel of the box to calculate q
        Rs[pos,2] = std_deviations[1]
            
        params_new.append(params)
        params_std_new.append(std_deviations)
        expected_frequences= exponential_function(Is[i,:,0], params[0], params[1], params[2])
        I_data = Is[i,:,1]
        I_modeled = expected_frequences
        I_sigma = np.sqrt(Is[i,:,1])
        chi_sq = chi_squared_reduced(I_data, I_modeled, I_sigma)
        print(f"chi-squared statistic = {chi_sq:1.2f}")
        dof = 3
        re_chi_sq = chi_squared_reduced(I_data, I_modeled, I_sigma, dof)
        print(f"reduced chi-squared = {re_chi_sq:1.2f}")
        chi_sq_sp = sp.stats.chisquare(I_data, np.sum(I_data)/np.sum(I_modeled)*I_modeled)
        print(f"chi-squared scipy = {chi_sq_sp[0]:1.2f}")
        # normalized_chi = (sp.stats.chisquare(Is[i,:,1], f_exp=expected_frequences)[0])/(len(Is[i,:,0])-3)
        # chi_new.append(normalized_chi)
        pos += 1
        Rs[0,3] = yslicestart
        p0_values = params_new[i]
        print(i)
        # print(params_new)
        # print(params_new[i])


############################################################
############################################################
        
        plt.figure()
        plt.scatter(Is[i,:,0], Is[i,:,1], marker = '.', label=r'Intensity at $q_{//}$ in the unit of pixel = %s' %i*delx) 
        plt.plot(Is[i,:,0], exponential_function(Is[i,:,0],params[0], params[1], params[2]),color = 'r', label = 'Fitted function')
        plt.ylabel('Intensity [A.U.]')
        plt.xlabel('Time [s]')
        plt.title('$q_{//}$:' + np.str_(np.round(convert_pixel_to_q(loop[i],y_avg)[1],decimals=2)))
        
        if save == 1:
            if filetimestamp == True:
                # current date and time
                now = datetime.now()
                # timestamp = datetime.timestamp(now)
                now = np.str_(now)
                now = now.replace('-','')
                now = now.replace(':','')
                now = now.replace(' ','')
                index = now.index('.')
                now = now[:index]
            else:
                now = ''

            print('Saving in respective folder.')

            directory_exists = os.path.isdir(data_dir + '%s_'%(uid) +'/' + 'static_analysis/' + '/I_vs_t/' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) + '_fits/')
            if directory_exists == False:
                os.makedirs(data_dir + '%s_'%(uid) +'/' + 'static_analysis/' + '/I_vs_t/' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) + '_fits/')

            fp = data_dir + '%s_'%(uid) +'/' + 'static_analysis/' + '/I_vs_t/' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) + '_fits/I_vs_t_q=%s'%(np.str_(np.round(convert_pixel_to_q(loop[i],y_avg)[1],decimals=2))) + '_fits_' + now + '.png'

            plt.savefig(fp,bbox_inches='tight') #
        
        plt.show()
    
    ##Exponential fit end#############################################


    #write the set parameters into your Rs
    Rs[0,3] = yslicestart
    Rs[1,3] = ysliceend
    Rs[2,3] = xslicestart
    Rs[3,3] = xsliceend
    Rs[4,3] = delx
    Rs[5,3] = startframe
    Rs[6,3] = endframe
    Rs[7,3] = interpolate*1
    
    ##Plot R vs q// start############################
    R_copy = Rs
    print(R_copy)
    to_delete = []
    # for i in tqdm(range(int(len(R_copy[:,1])))):
    #     # if (np.abs(R_copy[:,1][i]))/4 < np.abs(R_copy[:,2][i]): #delete those with high errors here choosing 1/3 
    #     if (np.abs(R_copy[:,1][i]))/2 < np.abs(R_copy[:,2][i]): #delete those with high errors here choosing 1/3 
    #         to_delete.append(i)
    #     print(to_delete)

    R_copy = np.delete(R_copy,to_delete,0)
    print(R_copy)
    
    plt.figure()
    plt.errorbar(R_copy[:,0], R_copy[:,1]*1E3,yerr=R_copy[:,2]*1E3, color='black', fmt='.k', ecolor='lightgray', elinewidth=1, 
                 capsize=3, label= 'R at ' + r'$q_z$ = ' + np.str_(np.round(convert_pixel_to_q(xslicestart,yslicestart+np.absolute(ysliceend-yslicestart)//2)[2],decimals=3))
                 + r' $nm^{-1}$' )
#     plt.ylim(-50, 40)
    plt.ylabel(r'R($q_{y}$) $10^{-3}$ [$s^{-1}$]')
    plt.xlabel(r'$q_{//}$ [$nm^{-1}$]')
    plt.legend(loc='best')
    
    if save == 1:
        if filetimestamp == True:
            # current date and time
            now = datetime.now()
            # timestamp = datetime.timestamp(now)
            now = np.str_(now)
            now = now.replace('-','')
            now = now.replace(':','')
            now = now.replace(' ','')
            index = now.index('.')
            now = now[:index]
        else:
            now = ''

        print('Saving in respective folder.')

        directory_exists = os.path.isdir(data_dir + '%s_'%(uid) +'/' + 'static_analysis/')
        if directory_exists == False:
            os.makedirs(data_dir)

        fp = data_dir + '%s_'%(uid) +'/' + 'static_analysis/' + 'R_vs_q@qz_prime=' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) +  '_' + now + '.png'

        plt.savefig(fp,bbox_inches='tight') #
    
    plt.show()
    ##Plot R vs q// end##############################
    
    directory_exists = os.path.isdir(data_dir + '%s_'%(uid) +'/' + 'static_analysis/')
    # ion_angle = md['ion angle'].replace(' ', '_')
    # name = md['sample'] +'_'+ ion_angle +'_' + md['gas'] + '_'+'Energy'+  md['beam voltage']  +'_%s_'%(uid)
    if directory_exists == False:
        os.makedirs(data_dir + '%s_'%(uid) +'/' + 'static_analysis/')
    
    
    # from datetime import datetime
    # current date and time
    now = datetime.now()
    # timestamp = datetime.timestamp(now)
    now = str(now)
    now = now.replace('-','')
    now = now.replace(':','')
    now = now.replace(' ','')
    index = now.index('.')
    now = now[:index]
    
    # fp = data_dir + '%s_'%(uid) +'/' + 'static_analysis/' + name
    fp = data_dir + '%s_'%(uid) +'/' + 'static_analysis/'
    np.save(fp + 'Rs_' + now, Rs)
    np.save(fp + 'Is_' + now, Is)
    np.save(fp + 'qs_' + now, qs)
    np.save(fp + 'params_' + now, np.asarray(params_new))
    np.save(fp + 'params_std_' + now, np.asarray(params_std_new))
    np.save(fp + 'chi_' + now, np.asarray(chi_new))
    return(Rs,Is,qs,np.asarray(params_new),np.asarray(params_std_new),np.asarray(chi_new))


### V2 version
def read_and_get_R_along_q_parallel_simple(Is,yslicestart,ysliceend,xslicestart,xsliceend,delx,startframe,endframe, p0_values, interpolate=False, save = 0, filetimestamp = True):
    """
     interpolating the modular gaps may yield better results
     
     this is a code where the R values are extracted by first plotting I vs t. here I vs t is for the same time frame for all wavenumbers
     
     in this:
     You will be able to get not only R, but also other fitting parameters. 
     it will save the final results as numpy files

     Major update for V2:
     Data is not calculated in this function, but being calculated by the visualize function and delivered as Is into this function
     So, all the potential data corrections (bin, smooth, filter, ...) are handled in the visualize function, here is just focusing on fitting and R extraction
    
    """
    #define an empty list for params, params-std and chi. those will correspond to R. the outputs will have the same data structure as the read_and_get_R_along_q_parallel_chi_optimized
    import scipy as sp
    from scipy.optimize import least_squares

    loop = np.arange(xslicestart,xsliceend,delx)
    Rs = np.zeros((len(loop),4))
    qs = np.zeros((len(loop),1))
    params_new = []
    params_std_new = []
    chi_new = []
    to_delete_ = []
    pos = 0
    y_avg = (ysliceend-yslicestart)//2
    params_init = p0_values
    
    
    for j in tqdm(range(len(loop))):
        # Loading p0_values for the fitting
        # Check each row to see if its last element matches `j`
        print('j:',j)
        for row in params_init:
            if row[-1] == j:
                p0_values = row[:3]
        
        # Load data
        y = Is[j,:,1]
        x = Is[j,:,0]
        
        # Fit exponential model to data
        print(p0_values)
        params, params_covariance = optimize.curve_fit(exponential_function, x, y, sigma = np.sqrt(y), p0=p0_values, maxfev=5000)
        std_deviations = np.sqrt(np.diag(params_covariance))
        Rs[pos,1] = params[1]
        Rs[pos,0] = convert_pixel_to_q(loop[j]+(delx)/2,(ysliceend-yslicestart)/2)[1]#(i+(delx)/2) #extract q... select the center pixel of the box to calculate q
        Rs[pos,2] = std_deviations[1]
            
        params_new.append(params)
        params_std_new.append(std_deviations)
        expected_frequences= exponential_function(x, params[0], params[1], params[2])
        I_data = y
        I_modeled = expected_frequences
        I_sigma = np.sqrt(y)
        chi_sq = chi_squared_reduced(I_data, I_modeled, I_sigma)
        print(f"chi-squared statistic = {chi_sq:1.2f}")
        dof = 3
        re_chi_sq = chi_squared_reduced(I_data, I_modeled, I_sigma, dof)
        print(f"reduced chi-squared = {re_chi_sq:1.2f}")
        chi_sq_sp = sp.stats.chisquare(I_data, np.sum(I_data)/np.sum(I_modeled)*I_modeled)
        print(f"chi-squared scipy = {chi_sq_sp[0]:1.2f}")
        # normalized_chi = (sp.stats.chisquare(y[:cutoff+1], f_exp=expected_frequences)[0])/(len(x[:cutoff+1]])-3)
        # chi_new.append(normalized_chi)
        pos += 1
        Rs[0,3] = yslicestart
        p0_values = params_new[j]
        
        
        ############################################################
        ############################################################
        
        plt.figure()
        plt.scatter(x, y, marker = '.', label=r'Intensity at $q_{//}$ in the unit of pixel = %s' %j*delx) 
        plt.plot(x, exponential_function(x,params[0], params[1], params[2]),color = 'r', label = 'Fitted function')
        plt.ylabel('Intensity [A.U.]')
        plt.xlabel('Time [s]')
        plt.title('$q_{//}$:' + np.str_(np.round(convert_pixel_to_q(loop[j],y_avg)[1],decimals=2)))
    
    
        if save == 1:
            if filetimestamp == True:
                # current date and time
                now = datetime.now()
                # timestamp = datetime.timestamp(now)
                now = np.str_(now)
                now = now.replace('-','')
                now = now.replace(':','')
                now = now.replace(' ','')
                index = now.index('.')
                now = now[:index]
            else:
                now = ''
        
            print('Saving in respective folder.')
        
            directory_exists = os.path.isdir(data_dir + '%s_'%(uid) +'/' + 'static_analysis/' + '/I_vs_t/' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) + '_fits/')
            if directory_exists == False:
                os.makedirs(data_dir + '%s_'%(uid) +'/' + 'static_analysis/' + '/I_vs_t/' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) + '_fits/')
        
            fp = data_dir + '%s_'%(uid) +'/' + 'static_analysis/' + '/I_vs_t/' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) + '_fits/I_vs_t_q=%s'%(np.str_(np.round(convert_pixel_to_q(loop[j],y_avg)[1],decimals=2))) + '_fits_' + now + '.png'
        
            plt.savefig(fp,bbox_inches='tight') #
        
        plt.show()

    ##Exponential fit end#############################################


    #write the set parameters into your Rs
    Rs[0,3] = yslicestart
    Rs[1,3] = ysliceend
    Rs[2,3] = xslicestart
    Rs[3,3] = xsliceend
    Rs[4,3] = delx
    Rs[5,3] = startframe
    Rs[6,3] = endframe
    Rs[7,3] = interpolate*1
    
    ##Plot R vs q// start############################
    R_copy = Rs
    print(R_copy)
    to_delete = []
    # for i in tqdm(range(int(len(R_copy[:,1])))):
    #     # if (np.abs(R_copy[:,1][i]))/4 < np.abs(R_copy[:,2][i]): #delete those with high errors here choosing 1/3 
    #     if (np.abs(R_copy[:,1][i]))/2 < np.abs(R_copy[:,2][i]): #delete those with high errors here choosing 1/3 
    #         to_delete.append(i)
    #     print(to_delete)

    R_copy = np.delete(R_copy,to_delete,0)
    print(R_copy)
    
    plt.figure()
    plt.errorbar(R_copy[:,0], R_copy[:,1]*1E3,yerr=R_copy[:,2]*1E3, color='black', fmt='.k', ecolor='lightgray', elinewidth=1, 
                 capsize=3, label= 'R at ' + r'$q_z$ = ' + np.str_(np.round(convert_pixel_to_q(xslicestart,yslicestart+np.absolute(ysliceend-yslicestart)//2)[2],decimals=3))
                 + r' $nm^{-1}$' )
#     plt.ylim(-50, 40)
    plt.ylabel(r'R($q_{y}$) $10^{-3}$ [$s^{-1}$]')
    plt.xlabel(r'$q_{//}$ [$nm^{-1}$]')
    plt.legend(loc='best')
    
    if save == 1:
        if filetimestamp == True:
            # current date and time
            now = datetime.now()
            # timestamp = datetime.timestamp(now)
            now = np.str_(now)
            now = now.replace('-','')
            now = now.replace(':','')
            now = now.replace(' ','')
            index = now.index('.')
            now = now[:index]
        else:
            now = ''

        print('Saving in respective folder.')

        directory_exists = os.path.isdir(data_dir + '%s_'%(uid) +'/' + 'static_analysis/')
        if directory_exists == False:
            os.makedirs(data_dir)

        fp = data_dir + '%s_'%(uid) +'/' + 'static_analysis/' + 'R_vs_q@qz_prime=' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) +  '_' + now + '.png'

        plt.savefig(fp,bbox_inches='tight') #
    
    plt.show()
    ##Plot R vs q// end##############################
    
    directory_exists = os.path.isdir(data_dir + '%s_'%(uid) +'/' + 'static_analysis/')
    # ion_angle = md['ion angle'].replace(' ', '_')
    # name = md['sample'] +'_'+ ion_angle +'_' + md['gas'] + '_'+'Energy'+  md['beam voltage']  +'_%s_'%(uid)
    if directory_exists == False:
        os.makedirs(data_dir + '%s_'%(uid) +'/' + 'static_analysis/')
    
    
    # from datetime import datetime
    # current date and time
    now = datetime.now()
    # timestamp = datetime.timestamp(now)
    now = str(now)
    now = now.replace('-','')
    now = now.replace(':','')
    now = now.replace(' ','')
    index = now.index('.')
    now = now[:index]
    
    # fp = data_dir + '%s_'%(uid) +'/' + 'static_analysis/' + name
    fp = data_dir + '%s_'%(uid) +'/' + 'static_analysis/'
    np.save(fp + 'Rs_' + now, Rs)
    np.save(fp + 'Is_' + now, Is)
    np.save(fp + 'qs_' + now, qs)
    np.save(fp + 'params_' + now, np.asarray(params_new))
    np.save(fp + 'params_std_' + now, np.asarray(params_std_new))
    np.save(fp + 'chi_' + now, np.asarray(chi_new))
    return(Rs,Is,qs,np.asarray(params_new),np.asarray(params_std_new),np.asarray(chi_new))
    



###V2_based New version, using chi_sq to determine the fit ending frame 
def read_and_get_R_along_q_parallel_tfinal_linfit(Is,yslicestart,ysliceend,xslicestart,xsliceend,delx,startframe,endframe, p0_values, interpolate=False, save = 0, filetimestamp = True, linfit_start=200, linfit_step=100, linfit_end=2000, threshold_chi_sq = 5):
    """
     interpolating the modular gaps may yield better results
     
     this is a code where the R values are extracted by first plotting I vs t. here I vs t is for the same time frame for all wavenumbers
     
     in this:
     You will be able to get not only R, but also other fitting parameters. 
     it will save the final results as numpy files

     Major update for this:
     - Need to run visualize the data first!!! Here the start/end frame# is just for metadata storage.
     - First search the best fit ending time, by doing a linear exp. fit with an increasing fitting ending time
     - Using the chi_sq value to determine the good fitting ending time
     - linfit_start/step/end are the actual frame # for the search of good fitting ending time, step needs to be no smaller than the frame_separation value
     - Once the chi_sq of the search exceeds the threshold, the search stops. The cutoff index and the p0_values will rewind back to the time right before exceeding the threshold
     - BIG CHANGE: Introducing one more column for Rs (from 4 columns to 5). This column [4] is for storing the good fit ending frame (cutoff).
    
    """

    import scipy as sp
    from scipy.optimize import least_squares

    loop = np.arange(xslicestart,xsliceend,delx)
    Rs = np.zeros((len(loop),5))
    qs = np.zeros((len(loop),1))
    params_new = []
    params_std_new = []
    chi_new = []
    to_delete_ = []
    pos = 0
    y_avg = (ysliceend-yslicestart)//2
    params_init = p0_values

    t_start = linfit_start//frame_separation #frame #
    skip = linfit_step//frame_separation #frame #
    t_final = linfit_end//frame_separation #frame #

    
    for j in tqdm(range(len(loop))):
        
        # Check each row to see if its last element matches `j`
        # print('j:',j)
        for row in params_init:
            if row[-1] == j:
                p0_values = row[:3]

        print('p0 values for finding the final time:', p0_values)
        # Load data
        y = Is[j,:,1]
        x = Is[j,:,0]

        #reset p0_values reservoir for good end-time search fit
        p0_values_tfinal = []
        p0_values_tfinal.append(p0_values)

        # Step 1: Calculate Exp. Fits w/ Increasing Final Time
        for i in range(t_start, t_final, skip):
            params_tfinal, params_covariance_tfinal = optimize.curve_fit(exponential_function, x[:i], y[:i], sigma = np.sqrt(y[:i]), p0=p0_values, maxfev=5000)
            std_deviations_tfinal = np.sqrt(np.diag(params_covariance_tfinal))
        
            # plt.figure()
            # plt.scatter(x[:i], y[:i], marker = '.', label=r'Intensity at $q_{//}$ in the unit of pixel = %s' %j*delx) 
            # plt.plot(x[:i], exponential_function(x[:i],params_tfinal[0], params_tfinal[1], params_tfinal[2]),color = 'r', label = 'Fitted function')
            # plt.ylabel('Intensity [A.U.]')
            # plt.xlabel('Time [s]')
            # plt.show()

            # Step 2: Calculate Chi_sq
            expected_frequences_tfinal = exponential_function(x[:i], params_tfinal[0], params_tfinal[1], params_tfinal[2])
            I_data_tfinal = y[:i]
            I_modeled_tfinal = expected_frequences_tfinal
            I_sigma_tfinal = np.sqrt(y[:i])
            chi_sq_tfinal = chi_squared_reduced(I_data_tfinal, I_modeled_tfinal, I_sigma_tfinal)
            print(f"frame# = {i*frame_separation}, chi-squared statistic = {chi_sq_tfinal:1.2f}")
            # dof = 3
            # re_chi_sq = chi_squared_reduced(I_data, I_modeled, I_sigma, dof)
            # print(f"reduced chi-squared = {re_chi_sq:1.2f}")

            # print('p0 values:',p0_values)
            # print('params:',params_tfinal)
            p0_values = params_tfinal # for using the fitting params from the 1st iteration as the p0_values for the next iteration
            p0_values_tfinal.append(params_tfinal) ## store the params_tfinal into an array to access the params before the cutoff frames, p0_values_tfinal[-3] will be the frame before chi_sq exceeding the threshold
            # print('test',p0_values)

            # Step 3: Find cutoff index using Chi_sq
            cutoff = None
            threshold = threshold_chi_sq
            if chi_sq_tfinal>threshold:
                if i == t_start:
                    cutoff = i
                else:
                    cutoff = i-skip 
                break


        if cutoff is None:
            cutoff = len(y)  # Use all data if no cutoff found

        
        if cutoff == t_start:
            p0_values_R = p0_values_tfinal[-2]
        else:
            p0_values_R = p0_values_tfinal[-3]
            

        # Step 5: Fit exponential model to extract R to data up to cutoff
        print('p0 values for actual R extraction fit:', p0_values_R)
        params, params_covariance = optimize.curve_fit(exponential_function, x[:cutoff], y[:cutoff], sigma = np.sqrt(y[:cutoff]), p0=p0_values_R, maxfev=5000)
        std_deviations = np.sqrt(np.diag(params_covariance))
        Rs[pos,1] = params[1]
        Rs[pos,0] = convert_pixel_to_q(loop[j]+(delx)/2,(ysliceend-yslicestart)/2)[1]#(i+(delx)/2) #extract q... select the center pixel of the box to calculate q
        Rs[pos,2] = std_deviations[1]

        Rs[pos,4] = cutoff*frame_separation #good fit ending frame#
        
        params_new.append(params)
        params_std_new.append(std_deviations)
        expected_frequences= exponential_function(x[:cutoff], params[0], params[1], params[2])
        I_data = y[:cutoff]
        I_modeled = expected_frequences
        I_sigma = np.sqrt(y[:cutoff])
        chi_sq = chi_squared_reduced(I_data, I_modeled, I_sigma)
        print(f"chi-squared statistic = {chi_sq:1.2f}")
        dof = 3
        re_chi_sq = chi_squared_reduced(I_data, I_modeled, I_sigma, dof)
        print(f"reduced chi-squared = {re_chi_sq:1.2f}")
        chi_sq_sp = sp.stats.chisquare(I_data, np.sum(I_data)/np.sum(I_modeled)*I_modeled)
        print(f"chi-squared scipy = {chi_sq_sp[0]:1.2f}")
        # normalized_chi = (sp.stats.chisquare(y[:cutoff], f_exp=expected_frequences)[0])/(len(x[:cutoff]])-3)
        # chi_new.append(normalized_chi)
        pos += 1
        Rs[0,3] = yslicestart
        p0_values = params_new[j]
        print(f"q// number: {j}, Cutoff index: {cutoff*frame_separation}")
        
        
        ############################################################
        ############################################################

        plt.figure()
        plt.scatter(x[:cutoff], y[:cutoff], marker = '.', label=r'Intensity at $q_{//}$ in the unit of pixel = %s' %j*delx) 
        plt.plot(x[:cutoff], exponential_function(x[:cutoff],params[0], params[1], params[2]),color = 'r', label = 'Fitted function')
        plt.ylabel('Intensity [A.U.]')
        plt.xlabel('Time [s]')
        plt.title('$q_{//}$:' + np.str_(np.round(convert_pixel_to_q(loop[j],y_avg)[1],decimals=2)))
    
    
        if save == 1:
            if filetimestamp == True:
                # current date and time
                now = datetime.now()
                # timestamp = datetime.timestamp(now)
                now = np.str_(now)
                now = now.replace('-','')
                now = now.replace(':','')
                now = now.replace(' ','')
                index = now.index('.')
                now = now[:index]
            else:
                now = ''
        
            print('Saving in respective folder.')
        
            directory_exists = os.path.isdir(data_dir + '%s_'%(uid) +'/' + 'static_analysis/' + '/I_vs_t/' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) + '_fits/')
            if directory_exists == False:
                os.makedirs(data_dir + '%s_'%(uid) +'/' + 'static_analysis/' + '/I_vs_t/' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) + '_fits/')
        
            fp = data_dir + '%s_'%(uid) +'/' + 'static_analysis/' + '/I_vs_t/' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) + '_fits/I_vs_t_q=%s'%(np.str_(np.round(convert_pixel_to_q(loop[j],y_avg)[1],decimals=2))) + '_fits_' + now + '.png'
        
            plt.savefig(fp,bbox_inches='tight') #
        
        plt.show()

    ##Exponential fit end#############################################


    #write the set parameters into your Rs
    Rs[0,3] = yslicestart
    Rs[1,3] = ysliceend
    Rs[2,3] = xslicestart
    Rs[3,3] = xsliceend
    Rs[4,3] = delx
    Rs[5,3] = startframe
    Rs[6,3] = endframe
    Rs[7,3] = interpolate*1
    
    ##Plot R vs q// start############################
    R_copy = Rs
    print(R_copy)
    to_delete = []
    # for i in tqdm(range(int(len(R_copy[:,1])))):
    #     # if (np.abs(R_copy[:,1][i]))/4 < np.abs(R_copy[:,2][i]): #delete those with high errors here choosing 1/3 
    #     if (np.abs(R_copy[:,1][i]))/2 < np.abs(R_copy[:,2][i]): #delete those with high errors here choosing 1/3 
    #         to_delete.append(i)
    #     print(to_delete)

    R_copy = np.delete(R_copy,to_delete,0)
    print(R_copy)
    
    plt.figure()
    plt.errorbar(R_copy[:,0], R_copy[:,1]*1E3,yerr=R_copy[:,2]*1E3, color='black', fmt='.k', ecolor='lightgray', elinewidth=1, 
                 capsize=3, label= 'R at ' + r'$q_z$ = ' + np.str_(np.round(convert_pixel_to_q(xslicestart,yslicestart+np.absolute(ysliceend-yslicestart)//2)[2],decimals=3))
                 + r' $nm^{-1}$' )
#     plt.ylim(-50, 40)
    plt.ylabel(r'R($q_{y}$) $10^{-3}$ [$s^{-1}$]')
    plt.xlabel(r'$q_{//}$ [$nm^{-1}$]')
    plt.legend(loc='best')
    
    if save == 1:
        if filetimestamp == True:
            # current date and time
            now = datetime.now()
            # timestamp = datetime.timestamp(now)
            now = np.str_(now)
            now = now.replace('-','')
            now = now.replace(':','')
            now = now.replace(' ','')
            index = now.index('.')
            now = now[:index]
        else:
            now = ''

        print('Saving in respective folder.')

        directory_exists = os.path.isdir(data_dir + '%s_'%(uid) +'/' + 'static_analysis/')
        if directory_exists == False:
            os.makedirs(data_dir)

        fp = data_dir + '%s_'%(uid) +'/' + 'static_analysis/' + 'R_vs_q@qz_prime=' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) +  '_' + now + '.png'

        plt.savefig(fp,bbox_inches='tight') #
    
    plt.show()
    ##Plot R vs q// end##############################
    
    directory_exists = os.path.isdir(data_dir + '%s_'%(uid) +'/' + 'static_analysis/')
    # ion_angle = md['ion angle'].replace(' ', '_')
    # name = md['sample'] +'_'+ ion_angle +'_' + md['gas'] + '_'+'Energy'+  md['beam voltage']  +'_%s_'%(uid)
    if directory_exists == False:
        os.makedirs(data_dir + '%s_'%(uid) +'/' + 'static_analysis/')
    
    
    # from datetime import datetime
    # current date and time
    now = datetime.now()
    # timestamp = datetime.timestamp(now)
    now = str(now)
    now = now.replace('-','')
    now = now.replace(':','')
    now = now.replace(' ','')
    index = now.index('.')
    now = now[:index]
    
    # fp = data_dir + '%s_'%(uid) +'/' + 'static_analysis/' + name
    fp = data_dir + '%s_'%(uid) +'/' + 'static_analysis/'
    np.save(fp + 'Rs_' + now, Rs)
    np.save(fp + 'Is_' + now, Is)
    np.save(fp + 'qs_' + now, qs)
    np.save(fp + 'params_' + now, np.asarray(params_new))
    np.save(fp + 'params_std_' + now, np.asarray(params_std_new))
    np.save(fp + 'chi_' + now, np.asarray(chi_new))
    return(Rs,Is,qs,np.asarray(params_new),np.asarray(params_std_new),np.asarray(chi_new))



###V3: V2_based New version, using chi_sq to determine the fit ending frame and always start the R extraction from high abs(q//) value to low value
def read_and_get_R_along_q_parallel_tfinal_linfit_adv_symetric(Is,yslicestart,ysliceend,xslicestart,xsliceend,delx,startframe,endframe, p0_values, interpolate=False, save = 0, filetimestamp = True, linfit_start=200, linfit_step=100, linfit_end=2000, threshold_chi_sq = 5):
    """
     interpolating the modular gaps may yield better results
     
     this is a code where the R values are extracted by first plotting I vs t. here I vs t is for the same time frame for all wavenumbers
     
     in this:
     You will be able to get not only R, but also other fitting parameters. 
     it will save the final results as numpy files

     Major update for this:
     - Need to run visualize the data first!!! Here the start/end frame# is just for metadata storage.
     - First search the best fit ending time, by doing a linear exp. fit with an increasing fitting ending time
     - Using the chi_sq value to determine the good fitting ending time
     - linfit_start/step/end are the actual frame # for the search of good fitting ending time, step needs to be no smaller than the frame_separation value
     - Once the chi_sq of the search exceeds the threshold, the search stops. The cutoff index and the p0_values will rewind back to the time right before exceeding the threshold
     - BIG CHANGE: Introducing one more column for Rs (from 4 columns to 5). This column [4] is for storing the good fit ending frame (cutoff).
     - For q// range covering both negative and positive side, R extraction always try to start from high abs(q//) value to low value

     V3:
     - params_new and params_std_new are stored as an array
     - bounds not working, probably needs to scale up the params first to make the bounds work...
    
    """

    import scipy as sp
    from scipy.optimize import least_squares

    loop = np.arange(xslicestart,xsliceend,delx)

    # Find the index of loop where positive q// start (first q// greater than or equal to 0)
    loop_q = np.zeros(len(loop))
    for k in range(len(loop)):
        loop_q[k] = convert_pixel_to_q(loop[k]+(delx)/2,(ysliceend-yslicestart)/2)[1] #extract q... select the center pixel of the box to calculate q
    q_zero_index = np.argmax(loop_q >= 0)
    print('q_zero_index:', q_zero_index)

    
    Rs = np.zeros((len(loop),5))
    qs = np.zeros((len(loop),1))
    
    # params_new = []
    # params_std_new = []
    
    # Array to store fitting results
    params_new = [None] * len(loop)  # Create an array of the same length as loop
    params_std_new = [None] * len(loop)
    
    chi_new = []
    to_delete_ = [] # for R
    pos = 0
    y_avg = (ysliceend-yslicestart)//2
    params_init = p0_values

    t_start = linfit_start//frame_separation #frame #
    skip = linfit_step//frame_separation #frame #
    t_final = linfit_end//frame_separation #frame #

    
    # for j in tqdm(range(len(loop))):
    ####################### From negative q// to 0###########################
    for j in tqdm(range(q_zero_index)):
        
        # Check each row to see if its last element matches `j`
        # print('j:',j)
        for row in params_init:
            if row[-1] == j:
                p0_values = row[:3]

        print('p0 values for finding the final time:', p0_values)
        # if p0_values[0] > 0:
        #     params_bounds = ([0.0, 0.0, -np.inf], [np.inf, np.inf, np.inf])
        # else:
        #     params_bounds = ([-np.inf, -np.inf, -np.inf], [0.0, 0.0, np.inf])

        # print('params_bounds', params_bounds)
        
        # Load data
        y = Is[j,:,1]
        x = Is[j,:,0]

        #reset p0_values reservoir for good end-time search fit
        p0_values_tfinal = []
        p0_values_tfinal.append(p0_values)

        # Step 1: Calculate Exp. Fits w/ Increasing Final Time
        for i in range(t_start, t_final, skip):
            params_tfinal, params_covariance_tfinal = optimize.curve_fit(exponential_function, x[:i], y[:i], sigma = np.sqrt(y[:i]), p0=p0_values, maxfev=5000)
            std_deviations_tfinal = np.sqrt(np.diag(params_covariance_tfinal))
        
            # plt.figure()
            # plt.scatter(x[:i], y[:i], marker = '.', label=r'Intensity at $q_{//}$ in the unit of pixel = %s' %j*delx) 
            # plt.plot(x[:i], exponential_function(x[:i],params_tfinal[0], params_tfinal[1], params_tfinal[2]),color = 'r', label = 'Fitted function')
            # plt.ylabel('Intensity [A.U.]')
            # plt.xlabel('Time [s]')
            # plt.show()

            # Step 2: Calculate Chi_sq
            expected_frequences_tfinal = exponential_function(x[:i], params_tfinal[0], params_tfinal[1], params_tfinal[2])
            I_data_tfinal = y[:i]
            I_modeled_tfinal = expected_frequences_tfinal
            I_sigma_tfinal = np.sqrt(y[:i])
            chi_sq_tfinal = chi_squared_reduced(I_data_tfinal, I_modeled_tfinal, I_sigma_tfinal)
            # print(f"frame# = {i*frame_separation}, chi-squared statistic = {chi_sq_tfinal:1.2f}")
            # dof = 3
            # re_chi_sq = chi_squared_reduced(I_data, I_modeled, I_sigma, dof)
            # print(f"reduced chi-squared = {re_chi_sq:1.2f}")

            # print('p0 values:',p0_values)
            # print('params:',params_tfinal)
            p0_values = params_tfinal # for using the fitting params from the 1st iteration as the p0_values for the next iteration
            p0_values_tfinal.append(params_tfinal) ## store the params_tfinal into an array to access the params before the cutoff frames, p0_values_tfinal[-3] will be the frame before chi_sq exceeding the threshold
            # print('test',p0_values)

            # Step 3: Find cutoff index using Chi_sq
            cutoff = None
            threshold = threshold_chi_sq
            if chi_sq_tfinal>threshold:
                if i == t_start:
                    cutoff = i
                else:
                    cutoff = i-skip 
                print(f"frame# = {cutoff*frame_separation}, chi-squared statistic = {chi_sq_tfinal:1.2f}")
                break


        if cutoff is None:
            cutoff = len(y)  # Use all data if no cutoff found

        
        if cutoff == t_start:
            p0_values_R = p0_values_tfinal[-2]
        else:
            p0_values_R = p0_values_tfinal[-3]
            

        # Step 5: Fit exponential model to extract R to data up to cutoff
        print('p0 values for actual R extraction fit:', p0_values_R)
        params, params_covariance = optimize.curve_fit(exponential_function, x[:cutoff], y[:cutoff], sigma = np.sqrt(y[:cutoff]), p0=p0_values_R, maxfev=5000)
        std_deviations = np.sqrt(np.diag(params_covariance))
        Rs[pos,1] = params[1]
        Rs[pos,0] = convert_pixel_to_q(loop[j]+(delx)/2,(ysliceend-yslicestart)/2)[1]#(i+(delx)/2) #extract q... select the center pixel of the box to calculate q
        Rs[pos,2] = std_deviations[1]

        Rs[pos,4] = cutoff*frame_separation #good fit ending frame#
        
        # params_new.append(params)
        # params_std_new.append(std_deviations)
        params_new[j] = params
        params_std_new[j] = std_deviations
        expected_frequences= exponential_function(x[:cutoff], params[0], params[1], params[2])
        I_data = y[:cutoff]
        I_modeled = expected_frequences
        I_sigma = np.sqrt(y[:cutoff])
        chi_sq = chi_squared_reduced(I_data, I_modeled, I_sigma)
        print(f"chi-squared statistic = {chi_sq:1.2f}")
        dof = 3
        re_chi_sq = chi_squared_reduced(I_data, I_modeled, I_sigma, dof)
        print(f"reduced chi-squared = {re_chi_sq:1.2f}")
        chi_sq_sp = sp.stats.chisquare(I_data, np.sum(I_data)/np.sum(I_modeled)*I_modeled)
        print(f"chi-squared scipy = {chi_sq_sp[0]:1.2f}")
        # normalized_chi = (sp.stats.chisquare(y[:cutoff], f_exp=expected_frequences)[0])/(len(x[:cutoff]])-3)
        # chi_new.append(normalized_chi)
        pos += 1
        Rs[0,3] = yslicestart
        p0_values = params_new[j]
        print(f"q// number: {j}, Cutoff index: {cutoff*frame_separation}")
        
        
        ############################################################
        ############################################################

        plt.figure()
        plt.scatter(x[:cutoff], y[:cutoff], marker = '.', label=r'Intensity at $q_{//}$ in the unit of pixel = %s' %j*delx) 
        plt.plot(x[:cutoff], exponential_function(x[:cutoff],params[0], params[1], params[2]),color = 'r', label = 'Fitted function')
        plt.ylabel('Intensity [A.U.]')
        plt.xlabel('Time [s]')
        plt.title('$q_{//}$:' + np.str_(np.round(convert_pixel_to_q(loop[j],y_avg)[1],decimals=2)))
    
    
        if save == 1:
            if filetimestamp == True:
                # current date and time
                now = datetime.now()
                # timestamp = datetime.timestamp(now)
                now = np.str_(now)
                now = now.replace('-','')
                now = now.replace(':','')
                now = now.replace(' ','')
                index = now.index('.')
                now = now[:index]
            else:
                now = ''
        
            print('Saving in respective folder.')
        
            directory_exists = os.path.isdir(data_dir + '%s_'%(uid) +'/' + 'static_analysis/' + '/I_vs_t/' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) + '_fits/')
            if directory_exists == False:
                os.makedirs(data_dir + '%s_'%(uid) +'/' + 'static_analysis/' + '/I_vs_t/' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) + '_fits/')
        
            fp = data_dir + '%s_'%(uid) +'/' + 'static_analysis/' + '/I_vs_t/' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) + '_fits/I_vs_t_q=%s'%(np.str_(np.round(convert_pixel_to_q(loop[j],y_avg)[1],decimals=2))) + '_fits_' + now + '.png'
        
            plt.savefig(fp,bbox_inches='tight') #
        
        plt.show()


    ####################### From positive q// to 0###########################
    for j in tqdm(range(len(loop)-1, q_zero_index-1, -1)):
        
        # Check each row to see if its last element matches `j`
        print('j:',j)
        for row in params_init:
            if row[-1] == j:
                p0_values = row[:3]

        print('p0 values for finding the final time:', p0_values)
        # if p0_values[0] > 0:
        #     params_bounds = ([0, 0, -np.inf], [np.inf, np.inf, np.inf])
        # else:
        #     params_bounds = ([-np.inf, -np.inf, -np.inf], [0, 0, np.inf])

        # print('params_bounds', params_bounds)
        
        # Load data
        y = Is[j,:,1]
        x = Is[j,:,0]

        #reset p0_values reservoir for good end-time search fit
        p0_values_tfinal = []
        p0_values_tfinal.append(p0_values)

        # Step 1: Calculate Exp. Fits w/ Increasing Final Time
        for i in range(t_start, t_final, skip):
            params_tfinal, params_covariance_tfinal = optimize.curve_fit(exponential_function, x[:i], y[:i], sigma = np.sqrt(y[:i]), p0=p0_values, maxfev=5000)
            std_deviations_tfinal = np.sqrt(np.diag(params_covariance_tfinal))
        
            # plt.figure()
            # plt.scatter(x[:i], y[:i], marker = '.', label=r'Intensity at $q_{//}$ in the unit of pixel = %s' %j*delx) 
            # plt.plot(x[:i], exponential_function(x[:i],params_tfinal[0], params_tfinal[1], params_tfinal[2]),color = 'r', label = 'Fitted function')
            # plt.ylabel('Intensity [A.U.]')
            # plt.xlabel('Time [s]')
            # plt.show()

            # Step 2: Calculate Chi_sq
            expected_frequences_tfinal = exponential_function(x[:i], params_tfinal[0], params_tfinal[1], params_tfinal[2])
            I_data_tfinal = y[:i]
            I_modeled_tfinal = expected_frequences_tfinal
            I_sigma_tfinal = np.sqrt(y[:i])
            chi_sq_tfinal = chi_squared_reduced(I_data_tfinal, I_modeled_tfinal, I_sigma_tfinal)
            # print(f"frame# = {i*frame_separation}, chi-squared statistic = {chi_sq_tfinal:1.2f}")
            # dof = 3
            # re_chi_sq = chi_squared_reduced(I_data, I_modeled, I_sigma, dof)
            # print(f"reduced chi-squared = {re_chi_sq:1.2f}")

            # print('p0 values:',p0_values)
            # print('params:',params_tfinal)
            p0_values = params_tfinal # for using the fitting params from the 1st iteration as the p0_values for the next iteration
            p0_values_tfinal.append(params_tfinal) ## store the params_tfinal into an array to access the params before the cutoff frames, p0_values_tfinal[-3] will be the frame before chi_sq exceeding the threshold
            # print('test',p0_values)

            # Step 3: Find cutoff index using Chi_sq
            cutoff = None
            threshold = threshold_chi_sq
            if chi_sq_tfinal>threshold:
                if i == t_start:
                    cutoff = i
                else:
                    cutoff = i-skip
                print(f"frame# = {cutoff*frame_separation}, chi-squared statistic = {chi_sq_tfinal:1.2f}")
                break


        if cutoff is None:
            cutoff = len(y)  # Use all data if no cutoff found

        
        if cutoff == t_start:
            p0_values_R = p0_values_tfinal[-2]
        else:
            p0_values_R = p0_values_tfinal[-3]
            

        # Step 5: Fit exponential model to extract R to data up to cutoff
        print('p0 values for actual R extraction fit:', p0_values_R)
        params, params_covariance = optimize.curve_fit(exponential_function, x[:cutoff], y[:cutoff], sigma = np.sqrt(y[:cutoff]), p0=p0_values_R, maxfev=5000)
        std_deviations = np.sqrt(np.diag(params_covariance))
        Rs[pos,1] = params[1]
        Rs[pos,0] = convert_pixel_to_q(loop[j]+(delx)/2,(ysliceend-yslicestart)/2)[1]#(i+(delx)/2) #extract q... select the center pixel of the box to calculate q
        Rs[pos,2] = std_deviations[1]

        Rs[pos,4] = cutoff*frame_separation #good fit ending frame#
        
        # params_new.append(params)
        # params_std_new.append(std_deviations)
        params_new[j] = params
        params_std_new[j] = std_deviations
        expected_frequences= exponential_function(x[:cutoff], params[0], params[1], params[2])
        I_data = y[:cutoff]
        I_modeled = expected_frequences
        I_sigma = np.sqrt(y[:cutoff])
        chi_sq = chi_squared_reduced(I_data, I_modeled, I_sigma)
        print(f"chi-squared statistic = {chi_sq:1.2f}")
        dof = 3
        re_chi_sq = chi_squared_reduced(I_data, I_modeled, I_sigma, dof)
        print(f"reduced chi-squared = {re_chi_sq:1.2f}")
        chi_sq_sp = sp.stats.chisquare(I_data, np.sum(I_data)/np.sum(I_modeled)*I_modeled)
        print(f"chi-squared scipy = {chi_sq_sp[0]:1.2f}")
        # normalized_chi = (sp.stats.chisquare(y[:cutoff], f_exp=expected_frequences)[0])/(len(x[:cutoff]])-3)
        # chi_new.append(normalized_chi)
        pos += 1
        Rs[0,3] = yslicestart
        p0_values = params_new[j]
        print(f"q// number: {j}, Cutoff index: {cutoff*frame_separation}")
        
        
        ############################################################
        ############################################################

        plt.figure()
        plt.scatter(x[:cutoff], y[:cutoff], marker = '.', label=r'Intensity at $q_{//}$ in the unit of pixel = %s' %j*delx) 
        plt.plot(x[:cutoff], exponential_function(x[:cutoff],params[0], params[1], params[2]),color = 'r', label = 'Fitted function')
        plt.ylabel('Intensity [A.U.]')
        plt.xlabel('Time [s]')
        plt.title('$q_{//}$:' + np.str_(np.round(convert_pixel_to_q(loop[j],y_avg)[1],decimals=2)))
    
    
        if save == 1:
            if filetimestamp == True:
                # current date and time
                now = datetime.now()
                # timestamp = datetime.timestamp(now)
                now = np.str_(now)
                now = now.replace('-','')
                now = now.replace(':','')
                now = now.replace(' ','')
                index = now.index('.')
                now = now[:index]
            else:
                now = ''
        
            print('Saving in respective folder.')
        
            directory_exists = os.path.isdir(data_dir + '%s_'%(uid) +'/' + 'static_analysis/' + '/I_vs_t/' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) + '_fits/')
            if directory_exists == False:
                os.makedirs(data_dir + '%s_'%(uid) +'/' + 'static_analysis/' + '/I_vs_t/' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) + '_fits/')
        
            fp = data_dir + '%s_'%(uid) +'/' + 'static_analysis/' + '/I_vs_t/' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) + '_fits/I_vs_t_q=%s'%(np.str_(np.round(convert_pixel_to_q(loop[j],y_avg)[1],decimals=2))) + '_fits_' + now + '.png'
        
            plt.savefig(fp,bbox_inches='tight') #
        
        plt.show()

    ##Exponential fit end#############################################


    #write the set parameters into your Rs
    Rs[0,3] = yslicestart
    Rs[1,3] = ysliceend
    Rs[2,3] = xslicestart
    Rs[3,3] = xsliceend
    Rs[4,3] = delx
    Rs[5,3] = startframe
    Rs[6,3] = endframe
    Rs[7,3] = interpolate*1
    
    ##Plot R vs q// start############################
    R_copy = Rs
    print(R_copy)
    to_delete = []
    # for i in tqdm(range(int(len(R_copy[:,1])))):
    #     # if (np.abs(R_copy[:,1][i]))/4 < np.abs(R_copy[:,2][i]): #delete those with high errors here choosing 1/3 
    #     if (np.abs(R_copy[:,1][i]))/2 < np.abs(R_copy[:,2][i]): #delete those with high errors here choosing 1/3 
    #         to_delete.append(i)
    #     print(to_delete)

    R_copy = np.delete(R_copy,to_delete,0)
    print(R_copy)
    
    plt.figure()
    plt.errorbar(R_copy[:,0], R_copy[:,1]*1E3,yerr=R_copy[:,2]*1E3, color='black', fmt='.k', ecolor='lightgray', elinewidth=1, 
                 capsize=3, label= 'R at ' + r'$q_z$ = ' + np.str_(np.round(convert_pixel_to_q(xslicestart,yslicestart+np.absolute(ysliceend-yslicestart)//2)[2],decimals=3))
                 + r' $nm^{-1}$' )
#     plt.ylim(-50, 40)
    plt.ylabel(r'R($q_{y}$) $10^{-3}$ [$s^{-1}$]')
    plt.xlabel(r'$q_{//}$ [$nm^{-1}$]')
    plt.legend(loc='best')
    
    if save == 1:
        if filetimestamp == True:
            # current date and time
            now = datetime.now()
            # timestamp = datetime.timestamp(now)
            now = np.str_(now)
            now = now.replace('-','')
            now = now.replace(':','')
            now = now.replace(' ','')
            index = now.index('.')
            now = now[:index]
        else:
            now = ''

        print('Saving in respective folder.')

        directory_exists = os.path.isdir(data_dir + '%s_'%(uid) +'/' + 'static_analysis/')
        if directory_exists == False:
            os.makedirs(data_dir)

        fp = data_dir + '%s_'%(uid) +'/' + 'static_analysis/' + 'R_vs_q@qz_prime=' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) +  '_' + now + '.png'

        plt.savefig(fp,bbox_inches='tight') #
    
    plt.show()
    ##Plot R vs q// end##############################
    
    directory_exists = os.path.isdir(data_dir + '%s_'%(uid) +'/' + 'static_analysis/')
    # ion_angle = md['ion angle'].replace(' ', '_')
    # name = md['sample'] +'_'+ ion_angle +'_' + md['gas'] + '_'+'Energy'+  md['beam voltage']  +'_%s_'%(uid)
    if directory_exists == False:
        os.makedirs(data_dir + '%s_'%(uid) +'/' + 'static_analysis/')
    
    
    # from datetime import datetime
    # current date and time
    now = datetime.now()
    # timestamp = datetime.timestamp(now)
    now = str(now)
    now = now.replace('-','')
    now = now.replace(':','')
    now = now.replace(' ','')
    index = now.index('.')
    now = now[:index]
    
    # fp = data_dir + '%s_'%(uid) +'/' + 'static_analysis/' + name
    fp = data_dir + '%s_'%(uid) +'/' + 'static_analysis/'
    np.save(fp + 'Rs_' + now, Rs)
    np.save(fp + 'Is_' + now, Is)
    np.save(fp + 'qs_' + now, qs)
    np.save(fp + 'params_' + now, np.asarray(params_new))
    np.save(fp + 'params_std_' + now, np.asarray(params_std_new))
    np.save(fp + 'chi_' + now, np.asarray(chi_new))
    return(Rs,Is,qs,np.asarray(params_new),np.asarray(params_std_new),np.asarray(chi_new))


    
### V2_based version, Function using a floating number of frames for fitting
def read_and_get_R_along_q_parallel_float(Is,yslicestart,ysliceend,xslicestart,xsliceend,delx,startframe,endframe, p0_values, interpolate=False, save = 0, filetimestamp = True, window_mv = 100, threshold_sigma = 2, min_frame = 100):
    """
     interpolating the modular gaps may yield better results
     
     this is a code where the R values are extracted by first plotting I vs t. here I vs t is for the same time frame for all wavenumbers
     
     in this:
     You will be able to get not only R, but also other fitting parameters. 
     it will save the final results as numpy files

     
    
    """
    #define an empty list for params, params-std and chi. those will correspond to R. the outputs will have the same data structure as the read_and_get_R_along_q_parallel_chi_optimized
    import scipy as sp
    from scipy.optimize import least_squares

    loop = np.arange(xslicestart,xsliceend,delx)
    Rs = np.zeros((len(loop),4))
    qs = np.zeros((len(loop),1))
    params_new = []
    params_std_new = []
    chi_new = []
    to_delete_ = []
    pos = 0
    y_avg = (ysliceend-yslicestart)//2
    params_init = p0_values
    
    
    for j in tqdm(range(len(loop))):
        # Check each row to see if its last element matches `j`
        print('j:',j)
        for row in params_init:
            if row[-1] == j:
                p0_values = row[:3]
        
        # Load data
        y = Is[j,:,1]
        x = Is[j,:,0]
        
        # Step 1: Compute Δy
        dy = np.diff(y)
        
        # Step 2: Compute ratios r
        r = dy[1:] / dy[:-1]
        
        # Step 3: Moving stats (window=10)
        w = window_mv//frame_separation
        mu = np.zeros_like(r)
        sigma = np.zeros_like(r)
        for i in range(len(r)):
            start = max(0, i - w + 1)
            mu[i] = np.mean(r[start:i+1])
            sigma[i] = np.std(r[start:i+1])
        
        # Step 4: Find cutoff index
        cutoff = None
        threshold = threshold_sigma  # 2 sigma
        min_frame_num = min_frame//frame_separation # minimum # of frame
        for i in range(len(r)):
            if abs(r[i] - mu[i]) > threshold * sigma[i] and i>min_frame_num:
                cutoff = i + 1  # Adjust for dy indices
                break
        
        if cutoff is None:
            cutoff = len(y)  # Use all data if no cutoff found
        
        # Step 5: Fit exponential model to data up to cutoff
        print(p0_values)
        params, params_covariance = optimize.curve_fit(exponential_function, x[:cutoff+1], y[:cutoff+1], sigma = np.sqrt(y[:cutoff+1]), p0=p0_values, maxfev=5000)
        std_deviations = np.sqrt(np.diag(params_covariance))
        Rs[pos,1] = params[1]
        Rs[pos,0] = convert_pixel_to_q(loop[j]+(delx)/2,(ysliceend-yslicestart)/2)[1]#(i+(delx)/2) #extract q... select the center pixel of the box to calculate q
        Rs[pos,2] = std_deviations[1]
            
        params_new.append(params)
        params_std_new.append(std_deviations)
        expected_frequences= exponential_function(x[:cutoff+1], params[0], params[1], params[2])
        I_data = y[:cutoff+1]
        I_modeled = expected_frequences
        I_sigma = np.sqrt(y[:cutoff+1])
        chi_sq = chi_squared_reduced(I_data, I_modeled, I_sigma)
        print(f"chi-squared statistic = {chi_sq:1.2f}")
        dof = 3
        re_chi_sq = chi_squared_reduced(I_data, I_modeled, I_sigma, dof)
        print(f"reduced chi-squared = {re_chi_sq:1.2f}")
        chi_sq_sp = sp.stats.chisquare(I_data, np.sum(I_data)/np.sum(I_modeled)*I_modeled)
        print(f"chi-squared scipy = {chi_sq_sp[0]:1.2f}")
        # normalized_chi = (sp.stats.chisquare(y[:cutoff+1], f_exp=expected_frequences)[0])/(len(x[:cutoff+1]])-3)
        # chi_new.append(normalized_chi)
        pos += 1
        Rs[0,3] = yslicestart
        p0_values = params_new[j]
        print(f"q// number: {j}, Cutoff index: {cutoff*frame_separation}")
        
        
        ############################################################
        ############################################################
        
        plt.figure()
        plt.scatter(x[:cutoff+1], y[:cutoff+1], marker = '.', label=r'Intensity at $q_{//}$ in the unit of pixel = %s' %j*delx) 
        plt.plot(x[:cutoff+1], exponential_function(x[:cutoff+1],params[0], params[1], params[2]),color = 'r', label = 'Fitted function')
        plt.ylabel('Intensity [A.U.]')
        plt.xlabel('Time [s]')
        plt.title('$q_{//}$:' + np.str_(np.round(convert_pixel_to_q(loop[j],y_avg)[1],decimals=2)))
    
    
        if save == 1:
            if filetimestamp == True:
                # current date and time
                now = datetime.now()
                # timestamp = datetime.timestamp(now)
                now = np.str_(now)
                now = now.replace('-','')
                now = now.replace(':','')
                now = now.replace(' ','')
                index = now.index('.')
                now = now[:index]
            else:
                now = ''
        
            print('Saving in respective folder.')
        
            directory_exists = os.path.isdir(data_dir + '%s_'%(uid) +'/' + 'static_analysis/' + '/I_vs_t/' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) + '_fits/')
            if directory_exists == False:
                os.makedirs(data_dir + '%s_'%(uid) +'/' + 'static_analysis/' + '/I_vs_t/' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) + '_fits/')
        
            fp = data_dir + '%s_'%(uid) +'/' + 'static_analysis/' + '/I_vs_t/' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) + '_fits/I_vs_t_q=%s'%(np.str_(np.round(convert_pixel_to_q(loop[j],y_avg)[1],decimals=2))) + '_fits_' + now + '.png'
        
            plt.savefig(fp,bbox_inches='tight') #
        
        plt.show()

    ##Exponential fit end#############################################


    #write the set parameters into your Rs
    Rs[0,3] = yslicestart
    Rs[1,3] = ysliceend
    Rs[2,3] = xslicestart
    Rs[3,3] = xsliceend
    Rs[4,3] = delx
    Rs[5,3] = startframe
    Rs[6,3] = endframe
    Rs[7,3] = interpolate*1
    
    ##Plot R vs q// start############################
    R_copy = Rs
    print(R_copy)
    to_delete = []
    # for i in tqdm(range(int(len(R_copy[:,1])))):
    #     # if (np.abs(R_copy[:,1][i]))/4 < np.abs(R_copy[:,2][i]): #delete those with high errors here choosing 1/3 
    #     if (np.abs(R_copy[:,1][i]))/2 < np.abs(R_copy[:,2][i]): #delete those with high errors here choosing 1/3 
    #         to_delete.append(i)
    #     print(to_delete)

    R_copy = np.delete(R_copy,to_delete,0)
    print(R_copy)
    
    plt.figure()
    plt.errorbar(R_copy[:,0], R_copy[:,1]*1E3,yerr=R_copy[:,2]*1E3, color='black', fmt='.k', ecolor='lightgray', elinewidth=1, 
                 capsize=3, label= 'R at ' + r'$q_z$ = ' + np.str_(np.round(convert_pixel_to_q(xslicestart,yslicestart+np.absolute(ysliceend-yslicestart)//2)[2],decimals=3))
                 + r' $nm^{-1}$' )
#     plt.ylim(-50, 40)
    plt.ylabel(r'R($q_{y}$) $10^{-3}$ [$s^{-1}$]')
    plt.xlabel(r'$q_{//}$ [$nm^{-1}$]')
    plt.legend(loc='best')
    
    if save == 1:
        if filetimestamp == True:
            # current date and time
            now = datetime.now()
            # timestamp = datetime.timestamp(now)
            now = np.str_(now)
            now = now.replace('-','')
            now = now.replace(':','')
            now = now.replace(' ','')
            index = now.index('.')
            now = now[:index]
        else:
            now = ''

        print('Saving in respective folder.')

        directory_exists = os.path.isdir(data_dir + '%s_'%(uid) +'/' + 'static_analysis/')
        if directory_exists == False:
            os.makedirs(data_dir)

        fp = data_dir + '%s_'%(uid) +'/' + 'static_analysis/' + 'R_vs_q@qz_prime=' + np.str_(np.round(convert_pixel_to_q(loop[1],y_avg)[2],decimals=2)) +  '_' + now + '.png'

        plt.savefig(fp,bbox_inches='tight') #
    
    plt.show()
    ##Plot R vs q// end##############################
    
    directory_exists = os.path.isdir(data_dir + '%s_'%(uid) +'/' + 'static_analysis/')
    # ion_angle = md['ion angle'].replace(' ', '_')
    # name = md['sample'] +'_'+ ion_angle +'_' + md['gas'] + '_'+'Energy'+  md['beam voltage']  +'_%s_'%(uid)
    if directory_exists == False:
        os.makedirs(data_dir + '%s_'%(uid) +'/' + 'static_analysis/')
    
    
    # from datetime import datetime
    # current date and time
    now = datetime.now()
    # timestamp = datetime.timestamp(now)
    now = str(now)
    now = now.replace('-','')
    now = now.replace(':','')
    now = now.replace(' ','')
    index = now.index('.')
    now = now[:index]
    
    # fp = data_dir + '%s_'%(uid) +'/' + 'static_analysis/' + name
    fp = data_dir + '%s_'%(uid) +'/' + 'static_analysis/'
    np.save(fp + 'Rs_' + now, Rs)
    np.save(fp + 'Is_' + now, Is)
    np.save(fp + 'qs_' + now, qs)
    np.save(fp + 'params_' + now, np.asarray(params_new))
    np.save(fp + 'params_std_' + now, np.asarray(params_std_new))
    np.save(fp + 'chi_' + now, np.asarray(chi_new))
    return(Rs,Is,qs,np.asarray(params_new),np.asarray(params_std_new),np.asarray(chi_new))
    
    
        
    # def model(x, a, b, c):
    #     return a + b * np.exp(c * x)
    
    # # Initial guesses for a, b, c (critical for convergence)
    # p0 = (y[0], y[1] - y[0], 0.1)  # Adjust as needed
    # params, _ = curve_fit(model, x[:cutoff+1], y[:cutoff+1], p0=p0, maxfev=10000)
    # a, b, c = params
    
    # print(f"q// number: {j}, Cutoff index: {cutoff*frame_separation}")
    # print(f"Parameters: a={a:.2f}, b={b:.2f}, c={c:.2f}")   

## V1 Based Version
"""a new extractions of Rs below... with Chi square optimization"""

def read_and_get_R_along_q_parallel_chi_optimized(yslicestart,ysliceend,xslicestart,xsliceend,delx,startframe,endframe, interpolate=False, chi_end_frame = 80, increment = 20, Structure_factor_correction =1):
    """
     interpolating the modular gaps may yield better results
     
     this is a code where the R values are extracted by first plotting I vs t. here I vs t is for the DIFFERENT time frame for all wavenumbers. the difference in time is determined by first plotting the chi squre values for each fit and then optimizing the right time scale for each wave number. this may or may not work well. It may perhaps introduce some stastical noise since the chi optimization will forcefully select normalized chi squares around 1.
     
     in this:
     You will be able to get not only R, but also other fitting parameters. 
     it will save the final results as numpy files
     I vs t values will not have the same length, depending on what wavenumber you are looking at
   
    
    chi_end_frame is the starting point for doing chi sqare test.
    
    For example, startframe = 100, endframe = 1000, chi_end_frame = 100 , where datatakingtime = 1 #read from metadata
    you will see chi square vs frame plot starting from 100 (correspond to actual frame #200) until 900 correspond to actual frame #1000
    
    you will see I vs time starting from 0 (correspond to actual frame #100) until 1000 (correspond to actual frame #1000)
    """
    loop = np.arange(xslicestart,xsliceend,delx)
    Is=np.zeros((len(loop),endframe-startframe,2))
    pos = 0
    qs = np.zeros((len(loop),1))
    for i in tqdm(range(startframe,endframe)):
        img = FD.rdframe(i)
        #interpolate the gaps
        if interpolate:
            import pandas
            df = pandas.DataFrame(img)
            mask_df = pandas.DataFrame(mask)
            mask_df = mask_df.replace(0,np.nan)
            df = df*mask_df
            df = df.interpolate(method='linear', limit_direction='forward', limit = 15, axis=1) #along x
            df = df.interpolate(method='linear', limit_direction='backward', axis=0) #along y
            df = df.replace(np.nan,0)
            img = df.values
        
        
        for j in range(len(loop)):
            Is[j,pos,0] = pos*datatakingtime #labelling time since it will be useful for fitting with log later .. use either i or pos here
            Is[j,pos,1] = Structure_factor_correction*(np.sum(img[yslicestart:ysliceend,loop[j]:loop[j]+delx]))#averaging not necessary .. summing is better for chi square test
            qs[j,0] = convert_pixel_to_q(loop[j]+(delx)/2,(ysliceend-yslicestart)/2)[1]#(i+(delx)/2) #extract q... select the center pixel of the box to calculate q
        pos += 1
    
    Is, qs_new, chi_now_new, params_new, params_std_new = chi_sqare_optimize(Is, qs, end_frame = chi_end_frame, frame_increment_for_chi = increment)
    #The following is to put the Rs in the fomat that most functions take
    Rs = np.zeros((len(qs_new),4))
    pos = 0
    for i in tqdm(range(len(qs_new))):
        Rs[pos,1] = params_new[i][1]
        Rs[pos,0] = qs_new[i]
        Rs[pos,2] = params_std_new[i][1]
        pos +=  1
    #write the set parameters into your Rs
    Rs[0,3] = yslicestart
    Rs[1,3] = ysliceend
    Rs[2,3] = xslicestart
    Rs[3,3] = xsliceend
    Rs[4,3] = delx
    Rs[5,3] = startframe
    Rs[6,3] = endframe
    Rs[7,3] = interpolate*1
    Rs[8,3] = chi_end_frame 
    Rs[9,3] = increment
 
    from datetime import datetime
    # current date and time
    now = datetime.now()
    # timestamp = datetime.timestamp(now)
    now = str(now)
    now = now.replace('-','')
    now = now.replace(':','')
    now = now.replace(' ','')
    index = now.index('.')
    now = now[:index]
    
    directory_exists = os.path.isdir(data_dir + '%s_'%(uid) +'/' + 'static_analysis/')
    ion_angle = md['ion angle'].replace(' ', '_')
    name = md['sample'] +'_'+ ion_angle +'_' + md['gas'] + '_'+'Energy'+  md['beam voltage']  +'_%s_'%(uid)
    if directory_exists == False:
        os.makedirs(data_dir + '%s_'%(uid) +'/' + 'static_analysis/')
    fp = data_dir + '%s_'%(uid) +'/' + 'static_analysis/' + name
    np.save(fp + '_Chi_optimized_Rs_' + now, Rs)
    np.save(fp + '_Chi_optimized_Is_' + now, Is)
    np.save(fp + '_Chi_optimized_qs_' + now, qs_new)
    np.save(fp+ '_Chi_optimized_chi_' + now , chi_now_new)
    np.save(fp+ '_Chi_optimized_params_' + now , params_new)
    np.save(fp+'_Chi_optimized_params_std_new_'  + now,params_std_new)
    
    return(Rs,Is,qs_new,params_new, params_std_new, chi_now_new) 

def chi_sqare_optimize(Is, qs, end_frame=200, frame_increment_for_chi = 20):
    import scipy as sp
    #the following loop goes through each ROI
    I_new = []
    q_new = []
    chi_new = []
    params_new = []
    params_std_new = []
    Num_ROIs = int(np.shape(Is)[0])
    
    param_bounds=([-np.inf,-np.inf,-np.inf],[np.inf,np.inf,np.inf])
    for i in tqdm(range(Num_ROIs)): #loops through all the ROIs
        chi_end_frame = end_frame
        append_ready = True #we will append the new values for the above .._new = [] only if fits are successful        
        try:
            params, params_covariance = optimize.curve_fit(exponential_function, Is[i,:chi_end_frame,0], Is[i,:chi_end_frame,1], sigma = np.sqrt(Is[i,:chi_end_frame,1]), p0=[1.3, (1)*0.04,0.1], bounds = param_bounds)#
            std_deviations = np.sqrt(np.diag(params_covariance))
        except RuntimeError:
            try:
                params, params_covariance = optimize.curve_fit(exponential_function, Is[i,:chi_end_frame,0], Is[i,:chi_end_frame,1], sigma = np.sqrt(Is[i,:chi_end_frame,1]), p0=[1.3, (-1)*0.04,0.1], bounds = param_bounds) #
                std_deviations = np.sqrt(np.diag(params_covariance))
            except RuntimeError:

                append_ready = False
            except ValueError:
                append_ready = False
        except ValueError:
            append_ready = False
    

        if append_ready:
            expected_frequences= exponential_function(Is[i,:chi_end_frame,0], params[0], params[1], params[2])
            normalized_chi = (sp.stats.chisquare(Is[i,:chi_end_frame,1], f_exp=expected_frequences)[0])/(len(Is[i,:chi_end_frame,0])-3)
            # the following lists for to be only used in the while loops and will be emptied again for a new ROIs
            chi = []
            frame_for_chi = []
            params_for_chi = []
            params_std_for_chi = []
            
            chi.append(normalized_chi)
            frame_for_chi.append(chi_end_frame)
            params_for_chi.append(params)
            params_std_for_chi.append(std_deviations)
            
            append_ready_2 = True #this is to stop looking if the fit fails in the while loop .. enable in the line below.. i don't know if it is worth it... maybe after some frames you may be able to fit again
            while chi_end_frame <= np.shape(Is)[1] and chi[-1] < 2.5:# and append_ready_2:
                chi_end_frame = chi_end_frame + frame_increment_for_chi 
                try:
                    params, params_covariance = optimize.curve_fit(exponential_function, Is[i,:chi_end_frame,0], Is[i,:chi_end_frame,1], sigma = np.sqrt(Is[i,:chi_end_frame,1]),p0=[1.3, 0.04,0.1], bounds = param_bounds) # 
                    std_deviations = np.sqrt(np.diag(params_covariance))
                except RuntimeError:
                    try:
                        params, params_covariance = optimize.curve_fit(exponential_function, Is[i,:chi_end_frame,0], Is[i,:chi_end_frame,1], sigma = np.sqrt(Is[i,:chi_end_frame,1]),p0=[1.3, (-1)*0.04,0.1], bounds = param_bounds) # 
                        std_deviations = np.sqrt(np.diag(params_covariance))
                    except RuntimeError:

                        append_ready_2 = False
                    except ValueError:
                        append_ready_2 = False
                except ValueError:
                    append_ready_2 = False
                
                if append_ready_2:
                    expected_frequences= exponential_function(Is[i,:chi_end_frame,0], params[0], params[1], params[2])
                    normalized_chi = (sp.stats.chisquare(Is[i,:chi_end_frame,1], f_exp=expected_frequences)[0])/(len(Is[i,:chi_end_frame,0])-3)

                    chi.append(normalized_chi)
                    frame_for_chi.append(chi_end_frame)
                    params_for_chi.append(params)
                    params_std_for_chi.append(std_deviations)
        if append_ready:
            last_chi = chi[-1]
            choice_of_chi = last_chi
            if len(chi) > 5:
                from scipy.stats import mode
                search_chi = np.asarray(chi)
                search_chi = np.round(search_chi*20,decimals = 0)
                modeis= mode(search_chi.tolist())[0]
                boolianlist = search_chi == modeis
                the_index = np.flatnonzero(boolianlist * search_chi)[-1] #take the last index of the chosen chi squares
             
                #make sure the chosen chi squre doesn't have a huge error bar
                chosen_indexes = np.flatnonzero(boolianlist * search_chi)
                #now params for the particular index
                last_index = -1
                the_params = params_for_chi[int(the_index)]
                the_params_std = params_std_for_chi[int(the_index)]
                while (np.abs(the_params[1])/4 < np.abs(the_params_std[1])) and (last_index > (-1)*len(chosen_indexes)): #for high errors ... those with high errors here choosing 1/3 
                       
                    last_index = last_index-1 
                    the_index = chosen_indexes[last_index] # change the index and go to a smaller index
                    the_params = params_for_chi[int(the_index)]
                
                if last_index != -1:
                    print('See graph below. The last index of mode chi has high error in Standard Deviation. A new  selected frame... = ' + str(frame_for_chi[the_index]) )
                       
                 
                #now after doing all of these effort, if the chi square is smaller than 0.6 and bigger than 1.4 use find nearest to 1            
                if float(chi[int(the_index)]) < 0.8 or float(chi[int(the_index)]) > 1.3:
                    chosen_chi, chosen_indexes = find_nearest(chi,[0.95,0.975,1,1.025,1.05,1.075,1.1,1.125,1.25])
                    #make sure the chosen chi squre doesn't have a huge error bar
                    #now params for the particular index
                    last_index = -1
                    the_index = chosen_indexes[-1]
                    the_params = params_for_chi[int(the_index)]
                    the_params_std = params_std_for_chi[int(the_index)]
                    while (np.abs(the_params[1])/4 < np.abs(the_params_std[1])) and (last_index > (-1)*len(chosen_indexes)): #for high errors ... those with high errors here choosing 1/3 
                        last_index = last_index-1 
                        the_index = chosen_indexes[last_index] # change the index and go to a smaller index
                        the_params = params_for_chi[int(the_index)]
                    print('See graph below. The Mode chi search gave chi square which is smaller than 0.6 and bigger than 1.4. Therefore, searched chi square around 1 manually. A new  selected frame... = ' + str(frame_for_chi[the_index]))
#                     if last_index != -1:
#                         print('See graph below. The last index of manual chi square pick did not work. A new index selected... index = ' + str(last_index) )

                  
                plt.figure()
                plt.scatter(frame_for_chi[:-1],chi[:-1],label = '{0}'.format(np.round(float(qs[i]), decimals = 4)) + r' $nm^{-1}$')
                frames_modified = np.asarray(frame_for_chi)
                chi_modified = np.asarray(chi)
                plt.scatter(frames_modified.ravel()[np.flatnonzero(boolianlist * search_chi)],chi_modified.ravel()[np.flatnonzero(boolianlist * search_chi)],c = 'r', label = 'Desired range')
                plt.ylabel(r'$\chi^2_\nu$')
                plt.xlabel('frame #')
                plt.legend(loc='best')
                plt.show()
                
                #after all of this effort, if b is positive in a is - in ae^(-2bt)+c fit, disregard this fit
                #this is unphysical scenario. the intensity drops even lower than the very intial value
                if (params_for_chi[int(the_index)][1] > 0 ) and (params_for_chi[int(the_index)][0] < 0):
                    print('Neglected the fit since R > 0 and a < 0')
                else:
                    I_new.append(Is[i,:frame_for_chi[int(the_index)],:])
                    q_new.append(qs[i])
                    chi_new.append(float(chi[int(the_index)]))
                    params_new.append(params_for_chi[int(the_index)])
                    params_std_new.append(params_std_for_chi[int(the_index)])

                plt.figure()
                plt.scatter(Is[i,:frame_for_chi[int(the_index)],0], Is[i,:frame_for_chi[int(the_index)],1], marker = '.', label='q = {0}'.format(np.round(float(qs[i]), decimals = 4)) + r' $nm^{-1}. \chi^2_v$' + ' ={0}'.format(np.round(float(chi[int(the_index)]), decimals = 3)) + '\nR = {0}'.format(np.round(float(params_for_chi[int(the_index)][1]), decimals = 3) *1E3) + ' ' + r'$ 10^{-3} s^{-1}$' + ' frame # = {0}'.format(frame_for_chi[int(the_index)]) + '\na = {0}'.format(np.round(float(params_for_chi[int(the_index)][0]), decimals = 3) *1E3) + ' c = {0}'.format(np.round(float(params_for_chi[int(the_index)][2]), decimals = 3) *1E3))
                plt.plot(Is[i,:frame_for_chi[int(the_index)],0], exponential_function(Is[i,:frame_for_chi[int(the_index)],0], params_for_chi[int(the_index)][0], params_for_chi[int(the_index)][1],params_for_chi[int(the_index)][2]))
                plt.ylabel('Intensity [A.U.]')
                plt.xlabel('Time [s]')
                plt.legend(loc='best')
                plt.show()
    return(np.asarray(I_new), np.asarray(q_new), np.asarray(chi_new), np.asarray(params_new),np.asarray(params_std_new))


############################################################################################################
########   xxxxxxxxxxxxxxxxxx Amplification Factor retriving codes  END    xxxxxxxxxxxxxxxxxxx ############
############################################################################################################


############################################################################################################
########   xxxxxxxxxxxxxxxxxx Amplification Factor plotting codes  START    xxxxxxxxxxxxxxxxxxx ############
############################################################################################################

def stitch(a,b):
    """
    used to stich the R values generated by read_and_get_R_along_q_parallel or the optimized one
    """
    c = np.zeros((len(a)+len(b),4))
    c[0:len(a),:] = a
    c[len(a):,:]=b
    return(c)

def plotRs(Rs, manual_name=''):#,yslicestart,ysliceend,xslicestart,xsliceend,delx,startframe,endframe,chitest=" no chi test "):
    '''
    This plots the R values vs q. 
    '''
    #write the set parameters into your Rs
    yslicestart,ysliceend,xslicestart,xsliceend,delx,startframe,endframe,interpolate, chi_end_frame, increment = 0,0,0,0,0,0,0,0,0,0
    yslicestart = Rs[0,3]
    ysliceend = Rs[1,3]
    xslicestart = Rs[2,3] 
    xsliceend = Rs[3,3] 
    delx = Rs[4,3] 
    startframe = Rs[5,3] 
    endframe = Rs[6,3] 
    interpolate = Rs[7,3] 
    chi_end_frame = Rs[8,3]  # won't be included in all Rs
    increment = Rs[9,3]  # won't be included in all Rs
 
    
    R_copy = Rs
    to_delete = []
    for i in range(int(len(R_copy[:,1]))):
        if (np.abs(R_copy[:,1][i]))/4 < np.abs(R_copy[:,2][i]): #delete those with high errors here choosing 1/3 
            to_delete.append(i)

    R_copy = np.delete(R_copy,to_delete,0)
    
    
    plt.figure()
    plt.errorbar(R_copy[:,0], R_copy[:,1]*1E3,yerr=R_copy[:,2]*1E3, color='black', fmt='.k', ecolor='lightgray', elinewidth=1, capsize=3, label= 'R at ' + r'$q_z$ = ' + str(np.round(convert_pixel_to_q(xslicestart,yslicestart+np.absolute(ysliceend-yslicestart)//2)[2],decimals=3)) + r' $nm^{-1}$' )
#     plt.ylim(-50, 40)
    plt.ylabel(r'R($q_{y}$) $10^{-3}$ [$s^{-1}$]')
    plt.xlabel(r'$q_{//}$ [$nm^{-1}$]')
    plt.legend(loc='best')
#     if chi_end_frame != 0:
#         more_label = ', chi_end_frame = {0}'.format(chi_end_frame) + ', increment = {0}'.format(increment)
#     plt.suptitle('yslicestart = {0}'.format(yslicestart) + 
#                  ', ysliceend = {0}'.format(ysliceend) + 
#                  ' \n xslicestart = {0}'.format(xslicestart) + 
#                  ', xsliceend = {0}'.format(xsliceend) + 
#                  ' \n delx = {0}'.format(delx) + 
#                  ' \n startframe = {0}'.format(startframe) + 
#                  ', endframe = {0}'.format(endframe) +more_label, fontsize=8)
    
    from datetime import datetime
    # current date and time
    now = datetime.now()
    # timestamp = datetime.timestamp(now)
    now = str(now)
    now = now.replace('-','')
    now = now.replace(':','')
    now = now.replace(' ','')
    index = now.index('.')
    now = now[:index]
    
    try:
        uid
    except NameError:
        print("well, uid WASN'T defined! saving in primary folder")
        fp = data_dir + manual_name +'_Rs_extracted_at_qz_'+ str(np.round(convert_pixel_to_q(xslicestart,yslicestart+(ysliceend-yslicestart)//2)[2],decimals=3)) + '_' + now + '.pdf'
    else:
        print("uid was defined. Saving in respective folder")
        directory_exists = os.path.isdir(data_dir + '%s_'%(uid) +'/' + 'static_analysis/')
        if directory_exists == False:
            os.makedirs(data_dir + '%s_'%(uid) +'/' + 'static_analysis/')
        ion_angle = md['ion angle'].replace(' ', '_')
        name = md['sample'] +'_'+ ion_angle +'_' + md['gas'] + '_'+'Energy'+  md['beam voltage']  +'_%s_'%(uid)
        fp = data_dir + '%s_'%(uid) +'/' + 'static_analysis/' + name +'_Rs_extracted_at_qz_'+ str(np.round(convert_pixel_to_q(xslicestart,yslicestart+(ysliceend-yslicestart)//2)[2],decimals=3)) + '_' + now + '.pdf'
    
    plt.savefig(fp,bbox_inches='tight')
    plt.show()
    
    
def plotRs_manuallabel(Rs,text,ylim):
    '''
    this is a simple code just to change the suptitle of the plot
    '''
    plt.figure()
    plt.scatter(Rs[:,0], Rs[:,1]*1E3, color = 'black', marker = '.', label='R')
    plt.ylabel(r'R($q_{y}$) ($10^{-3} s^{-1}$)')
    plt.xlabel(r'q ($nm^{-1}$)')
    #plt.ylim(bottom=-10.5)
    plt.legend(loc='best')
    plt.suptitle(text, fontsize=8)
    
    plt.show()
    print('the figure is not saved automatically. Please save manually')

def plot_intensity_for_all_pixel_box(Rs, Is, qs,separation=1,manual_name = '', select = False, select_q = [-0.22,0.22]):
    """will overlap the plots for all the ROIs' intensity vs time plots. 
    
    use either separation or select_q = [,insert wave numbers]..this is activted when select = True
    
    manual_name is for saving the pdf purposes.
    
    you can use this as long as Rs Is qs are generated from the same R extracting codes"""
    
    #write the set parameters into your Rs
    yslicestart,ysliceend,xslicestart,xsliceend,delx,startframe,endframe,interpolate, chi_end_frame, increment = 0,0,0,0,0,0,0,0,0,0
    yslicestart = Rs[0,3]
    ysliceend = Rs[1,3]
    xslicestart = Rs[2,3] 
    xsliceend = Rs[3,3] 
    delx = Rs[4,3] 
    startframe = Rs[5,3] 
    endframe = Rs[6,3] 
    interpolate = Rs[7,3] 
    chi_end_frame = Rs[8,3]  # won't be included in all Rs
    increment = Rs[9,3]  # won't be included in all Rs
    
    
    
    q_interest, q_index =find_nearest(qs, select_q)
    plt.figure()
    try:
    
        if select:
            for i in range(len(q_interest)):
                plt.scatter(Is[q_index[i],:,0], Is[q_index[i],:,1], marker = '.', label='' + r'$q_{//}$' + ' = {0}'.format(np.round(float(qs[q_index[i]]),decimals=3)) + r' $nm^{-1}$' )
            plt.ylabel('Intensity [A.U.]')
            plt.xlabel('Time [s]')
            plt.legend(loc='best')
#             plt.show()

        else:
            Num_ROIs = np.shape(Is)[0]
            for i in range(int(np.round(Num_ROIs/separation))):
                plt.scatter(Is[i*separation,:,0], Is[i*separation,:,1], marker = '.', label='' + r'$q_{//}$' + ' = {0}'.format(np.round(float(qs[i*separation]),decimals=3)) + r' $nm^{-1}$' )
            plt.ylabel('Intensity [A.U.]')
            plt.xlabel('Time [s]')
            plt.legend(loc='best')
#             plt.show()
    except IndexError:
        if select:
            for i in range(len(q_interest)):
                plt.scatter(Is[q_index[i]][:,0], Is[q_index[i]][:,1], marker = '.', label='' + r'$q_{//}$' + ' = {0}'.format(np.round(float(qs[q_index[i]]),decimals=3)) + r' $nm^{-1}$' )
            plt.ylabel('Intensity [A.U.]')
            plt.xlabel('Time [s]')
            plt.legend(loc='best')
#             plt.show()
#             print(a)

        else:
            Num_ROIs = np.shape(Is)[0]
            for i in range(int(np.round(Num_ROIs/separation))):
                plt.scatter(Is[i*separation][:,0], Is[i*separation][:,1], marker = '.', label='' + r'$q_{//}$' + ' = {0}'.format(np.round(float(qs[i*separation]),decimals=3)) + r' $nm^{-1}$' )
            plt.ylabel('Intensity [A.U.]')
            plt.xlabel('Time [s]')
            plt.legend(loc='best')
    
    from datetime import datetime
    # current date and time
    now = datetime.now()
    # timestamp = datetime.timestamp(now)
    now = str(now)
    now = now.replace('-','')
    now = now.replace(':','')
    now = now.replace(' ','')
    index = now.index('.')
    now = now[:index]
    
    try:
        uid
    except NameError:
        print("well, uid WASN'T defined! saving in primary folder")
        fp = data_dir + manual_name +'_Is_extracted'+ str(np.round(convert_pixel_to_q(xslicestart,yslicestart+(ysliceend-yslicestart)//2)[2],decimals=3))+ '_' + now  + '.pdf'
    else:
        print("uid was defined. Saving in respective folder")
        directory_exists = os.path.isdir(data_dir + '%s_'%(uid) +'/' + 'static_analysis/')
        if directory_exists == False:
            os.makedirs(data_dir + '%s_'%(uid) +'/' + 'static_analysis/')
        ion_angle = md['ion angle'].replace(' ', '_')
        name = md['sample'] +'_'+ ion_angle +'_' + md['gas'] + '_'+'Energy'+  md['beam voltage']  +'_%s_'%(uid)
        fp = data_dir + '%s_'%(uid) +'/' + 'static_analysis/' + name +'_Is_extracted'+ str(np.round(convert_pixel_to_q(xslicestart,yslicestart+(ysliceend-yslicestart)//2)[2],decimals=3)) + '_' + now + '.pdf'
    
    
    plt.savefig(fp,bbox_inches='tight')
    plt.show()
    
            
def fit_intensity_for_all_pixel_box(Rs, Is, qs, params, manual_name = '', separation=1 , select = False, select_q = [-0.22,0.22]):
    """will overlap the plots for all the ROIs' intensity vs time plots and fit them for you. 
    
    use either separation or select_q = [,insert wave numbers]..this is activted when select = True
    
    manual_name is for saving the pdf purposes.
    
    you can use this as long as Rs Is qs params are generated from the same R extracting codes"""
    
    #write the set parameters into your Rs
    yslicestart,ysliceend,xslicestart,xsliceend,delx,startframe,endframe,interpolate, chi_end_frame, increment = 0,0,0,0,0,0,0,0,0,0
    yslicestart = Rs[0,3]
    ysliceend = Rs[1,3]
    xslicestart = Rs[2,3] 
    xsliceend = Rs[3,3] 
    delx = Rs[4,3] 
    startframe = Rs[5,3] 
    endframe = Rs[6,3] 
    interpolate = Rs[7,3] 
    chi_end_frame = Rs[8,3]  # won't be included in all Rs
    increment = Rs[9,3]  # won't be included in all Rs
    
    q_interest, q_index =find_nearest(qs, select_q)
    plt.figure()
    try:
    
        if select:
            for i in range(len(q_interest)):
                plt.scatter(Is[q_index[i],:,0], Is[q_index[i],:,1], marker = '.', label='' + r'$q_{//}$' + ' = {0}'.format(np.round(float(qs[q_index[i]]),decimals=3)) + r' $nm^{-1}$' , alpha = 0.4)
                plt.plot(Is[q_index[i],:,0], exponential_function(Is[q_index[i],:,0], params[q_index[i]][0], params[q_index[i]][1],params[q_index[i]][2]))
            plt.ylabel('Intensity [A.U.]')
            plt.xlabel('Time [s]')
            plt.legend(loc='best')
#             plt.show()

        else:
            Num_ROIs = np.shape(Is)[0]
            for i in range(int(np.round(Num_ROIs/separation))):
                plt.scatter(Is[i*separation,:,0], Is[i*separation,:,1], marker = '.', label='' + r'$q_{//}$' + ' = {0}'.format(np.round(float(qs[i*separation]),decimals=3)) + r' $nm^{-1}$' , alpha = 0.7)
                plt.plot(Is[i*separation,:,0], exponential_function(Is[i*separation,:,0], params[i*separation][0], params[i*separation][1],params[i*separation][2]))
            plt.ylabel('Intensity [A.U.]')
            plt.xlabel('Time [s]')
            plt.legend(loc='best')
#             plt.show()
    except IndexError:
        if select:
            for i in range(len(q_interest)):
                plt.scatter(Is[q_index[i]][:,0], Is[q_index[i]][:,1], marker = '.', label='' + r'$q_{//}$' + ' = {0}'.format(np.round(float(qs[q_index[i]]),decimals=3)) + r' $nm^{-1}$' , alpha = 0.7)
                plt.plot(Is[q_index[i]][:,0], exponential_function(Is[q_index[i]][:,0], params[q_index[i]][0], params[q_index[i]][1],params[q_index[i]][2]))
            plt.ylabel('Intensity [A.U.]')
            plt.xlabel('Time [s]')
            plt.legend(loc='best')
#             plt.show()

        else:
            Num_ROIs = np.shape(Is)[0]
            for i in range(int(np.round(Num_ROIs/separation))):
                plt.scatter(Is[i*separation][:,0], Is[i*separation][:,1], marker = '.', label='' + r'$q_{//}$' + ' = {0}'.format(np.round(float(qs[i*separation]),decimals=3)) + r' $nm^{-1}$' , alpha = 0.7)
                plt.plot(Is[i*separation][:,0], exponential_function(Is[i*separation][:,0], params[i*separation][0], params[i*separation][1],params[i*separation][2]))
            plt.ylabel('Intensity [A.U.]')
            plt.xlabel('Time [s]')
            plt.legend(loc='best')
    
    
    
    from datetime import datetime
    # current date and time
    now = datetime.now()
    # timestamp = datetime.timestamp(now)
    now = str(now)
    now = now.replace('-','')
    now = now.replace(':','')
    now = now.replace(' ','')
    index = now.index('.')
    now = now[:index]
    
    try:
        uid
    except NameError:
        print("well, uid WASN'T defined! saving in primary folder")
        fp = data_dir + manual_name +'_Is_extracted_fitted'+ str(np.round(convert_pixel_to_q(xslicestart,yslicestart+(ysliceend-yslicestart)//2)[2],decimals=3))+ '_' + now  + '.pdf'
    else:
        print("uid was defined. Saving in respective folder")
        directory_exists = os.path.isdir(data_dir + '%s_'%(uid) +'/' + 'static_analysis/')
        if directory_exists == False:
            os.makedirs(data_dir + '%s_'%(uid) +'/' + 'static_analysis/')
        ion_angle = md['ion angle'].replace(' ', '_')
        name = md['sample'] +'_'+ ion_angle +'_' + md['gas'] + '_'+'Energy'+  md['beam voltage']  +'_%s_'%(uid)
        fp = data_dir + '%s_'%(uid) +'/' + 'static_analysis/' + name +'_Is_extracted_fitted'+ str(np.round(convert_pixel_to_q(xslicestart,yslicestart+(ysliceend-yslicestart)//2)[2],decimals=3)) + '_' + now + '.pdf'
    
    
    plt.savefig(fp)#,bbox_inches='tight')
    plt.show()

def read_and_plot_fit_intensity_along_q_parallel_on_computed_data(Is,yslicestart,ysliceend,xslicestart,xsliceend,delx,startframe,endframe, interpolation):
    '''
    Just input Is and it will try to fit them and plot them out for you. 
    '''
    
    for i in tqdm(range(np.shape(Is)[0])):
        plt.figure()
        plt.scatter(Is[i,:,0], Is[i,:,1], color = 'black', marker = '.', label='Data')
        try:
            params, params_covariance = optimize.curve_fit(exponential_function, Is[i,:,0], Is[i,:,1], p0=[1.3, 1*0.04,0.1])
        except RuntimeError:
            try:
                params, params_covariance = optimize.curve_fit(exponential_function, Is[i,:,0], Is[i,:,1], p0=[1.3, 1*(-1)*0.04,0.1])
            except RuntimeError:
                print('there was a fitting error. All variables set to zero')
                params[0], params[1],params[2] = 0, 0, 0
        plt.plot(Is[i,:,0], exponential_function(Is[i,:,0], params[0], params[1],params[2]),label='Fitted function')
        plt.ylabel('Intensity [A.U.]')
        plt.xlabel('Time')
        plt.legend(loc='best')
        if interpolation == False:
            text_toprint = 'no interpolation'
        else:
            text_toprint = 'gaps are interpolated'
        plt.suptitle('parameters for a*exp(2*b*x)+c are {0}'.format(params) + ' \n yslicestart = {0}'.format(yslicestart) + 
                     ', ysliceend = {0}'.format(ysliceend) + 
                     ' \n xslicestart = {0}'.format(xslicestart) + 
                     ', xsliceend = {0}'.format(xsliceend) + 
                     ' \n startframe = {0}'.format(startframe) + 
                     ', endframe = {0}'.format(endframe) +
                     text_toprint, fontsize=8)
        plt.show()
        
#         plt.savefig(' yslicestart = {0}'.format(yslicestart) + 
#                      ' ysliceend = {0}'.format(ysliceend) + 
#                      ' xslicestart = {0}'.format(xslicestart) + 
#                      ' xsliceend = {0}'.format(xsliceend) + 
#                      ' startframe = {0}'.format(startframe) + 
#                      ' endframe = {0}'.format(endframe)+
#                      text_toprint)


############################################################################################################
########   xxxxxxxxxxxxxxxxxx Amplification Factor plotting codes  START    xxxxxxxxxxxxxxxxxxx ############
############################################################################################################   

def find_nearest(array, value):
    '''
    
    Insert an array and find the nearest value to the one you specified. it will return the found value and 
    its index
    
    '''
    q_select = []
    q_select_indexes = []
    for i in range(len(value)):
        array = np.asarray(array)
        idx = (np.abs(array - value[i])).argmin()
        q_select.append(array[idx])
        q_select_indexes.append(idx)
    return (np.asarray(q_select),np.asarray(q_select_indexes))

def closest(lst, K):
    lst = np.asarray(lst)
    idx_closest = np.argmin(np.abs(lst - K))
    return idx_closest

            
############################################################################################################
########   xxxxxxxxxxxxxxxxxxxx plot Sq vs q START   xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx ############
############################################################################################################

from matplotlib.ticker import FormatStrFormatter
from scipy import stats

def savitzky_golay_1d(y, window_size, order, deriv=0, rate=1):
    r"""Smooth (and optionally differentiate) data with a Savitzky-Golay filter.
    The Savitzky-Golay filter removes high frequency noise from data.
    It has the advantage of preserving the original shape and
    features of the signal better than other types of filtering
    approaches, such as moving averages techniques.
    Parameters
    ----------
    y : array_like, shape (N,)
        the values of the time history of the signal.
    window_size : int
        the length of the window. Must be an odd integer number.
    order : int
        the order of the polynomial used in the filtering.
        Must be less then `window_size` - 1.
    deriv: int
        the order of the derivative to compute (default = 0 means only smoothing)
    Returns
    -------
    ys : ndarray, shape (N)
        the smoothed signal (or it's n-th derivative).
    Notes
    -----
    The Savitzky-Golay is a type of low-pass filter, particularly
    suited for smoothing noisy data. The main idea behind this
    approach is to make for each point a least-square fit with a
    polynomial of high order over a odd-sized window centered at
    the point.
    Examples
    --------
    t = np.linspace(-4, 4, 500)
    y = np.exp( -t**2 ) + np.random.normal(0, 0.05, t.shape)
    ysg = savitzky_golay(y, window_size=31, order=4)
    import matplotlib.pyplot as plt
    plt.plot(t, y, label='Noisy signal')
    plt.plot(t, np.exp(-t**2), 'k', lw=1.5, label='Original signal')
    plt.plot(t, ysg, 'r', label='Filtered signal')
    plt.legend()
    plt.show()
    References
    ----------
    .. [1] A. Savitzky, M. J. E. Golay, Smoothing and Differentiation of
       Data by Simplified Least Squares Procedures. Analytical
       Chemistry, 1964, 36 (8), pp 1627-1639.
    .. [2] Numerical Recipes 3rd Edition: The Art of Scientific Computing
       W.H. Press, S.A. Teukolsky, W.T. Vetterling, B.P. Flannery
       Cambridge University Press ISBN-13: 9780521880688
    """
    import numpy as np
    from math import factorial

    try:
        window_size = np.abs(int(window_size))
        order = np.abs(int(order))
    except ValueError:
        raise ValueError("window_size and order have to be of type int")
    if window_size % 2 != 1 or window_size < 1:
        raise TypeError("window_size size must be a positive odd number")
    if window_size < order + 2:
        raise TypeError("window_size is too small for the polynomials order")
    order_range = range(order+1)
    half_window = (window_size -1) // 2
    # precompute coefficients
    b = np.mat([[k**i for i in order_range] for k in range(-half_window, half_window+1)])
    m = np.linalg.pinv(b).A[deriv] * rate**deriv * factorial(deriv)
    # pad the signal at the extremes with
    # values taken from the signal itself
    firstvals = y[0] - np.abs( y[1:half_window+1][::-1] - y[0] )
    lastvals = y[-1] + np.abs(y[-half_window-1:-1][::-1] - y[-1])
    y = np.concatenate((firstvals, y, lastvals))
    return np.convolve( m[::-1], y, mode='valid')
from scipy import interpolate

def read_and_get_sq_q_at_different_t(select_frames = [], startframe = 0 , endframe = 0, frame_seperation = 0, bin_num = 1, xslice = [0,2160], yslice = 1450, interpolate = True, SG = False, box_size  = 59, polynomial_order = 1, logscale = True, norm_corrector = 1, ylim = [], feed_results=False, pixelinfo = np.zeros(2),sqs = [], i_s = [], q_z = 0, peakinfo = np.zeros((2,2)), loglogpeaktime = False, peakinset= False, linreg_onpeak = False, leftbottomwidthheight = [0.26, 0.7, 0.20, 0.15], save = 0):
    """
    
    I haven't implemented just plotting selected frames.
    
    this is to plot the intensity along q// at different times.
    you have the abolity to apply SG here ... set SG = True and then box_size, polynomial_order will have to be specified.
    
   log scale = True will plot the intensity in y axis in log scale
   
   y slice is along horizontal axis of the detector
   you may want to specify xslice so that you are only looking around the peak. 
   
   i haven't developed such that the metadat are not displayed 
    """
    if feed_results==False:
        sqs=[]
        i_s = []
        loop = np.arange(startframe,endframe,frame_seperation)
        if isinstance(yslice, list):
            y_avg = (yslice[1]+yslice[0])//2
        else:
            y_avg = yslice
        fig, ax = plt.subplots()
        ax.grid(color='grey', linestyle='-', which='both', axis = 'y', linewidth=1, alpha=0.2)
        for i in tqdm(loop):
            img=FD.rdframe(i)
            for j in range(bin_num):
                img+=FD.rdframe(i+j-bin_num//2)

            pixelinfo = np.linspace(np.round(convert_pixel_to_q(xslice[0],y_avg)[1],decimals=2), np.round(convert_pixel_to_q(xslice[1],y_avg)[1],decimals=2),len(img[y_avg,xslice[0]:xslice[1]])) #- 0.017
            #get the mask
            masker = np.average(mask[yslice[0]:yslice[1],xslice[0]:xslice[1]],axis=0).tolist() 
            masker = np.asarray(masker)
            masker[:] = 1
            masker[990:1030] = 0
            
# #             print(np.where(masker==0)[0])  ....then multiply 
            if SG:
                if interpolate:
                    df = pandas.DataFrame(img)
                    mask_df = pandas.DataFrame(mask)
                    # mask_df = mask_df.replace(0,np.nan)
                    df = df*mask_df
                    df = df.replace(0,np.nan)
                    df = df.interpolate(method='linear', limit_direction='forward', limit = 100, axis=1) #along x
                    df = df.interpolate(method='linear', limit_direction='backward', axis=0) #along y
                    df = df.replace(np.nan,0)
                    img = df.values
                    # plt.figure()
                    # ax = plt.gca()
                    # im = ax.imshow(img, origin = 'lower', norm=LogNorm(vmin=1, vmax=3e4),interpolation='none') #insert after image, --- norm=LogNorm(vmin=color_min, vmax=color_max),       vmin = color_min , vmax = color_max,
                    # ax.set_ylabel(r'Pixels')
                    # ax.set_xlabel(r'Pixels')
                
                Zf = sgolay2d( img, window_size=box_size, order=polynomial_order)
                if isinstance(yslice, list):
                    sq = np.average(Zf[yslice[0]:yslice[1],xslice[0]:xslice[1]],axis=0)
#                     f = interpolate.interp1d(pixelinfo, sq*norm_corrector*masker, kind = 'cubic')
# #                     print('here')
#                     sq = f(pixelinfo)
                    ax.scatter(pixelinfo, sq, marker = '.', label='t = ' + str(int(i*datatakingtime)) + ' s.') 
                else:
                    sq = Zf[yslice,xslice[0]:xslice[1]]
                    ax.scatter(pixelinfo, sq*norm_corrector*masker, marker = '.', label='t = ' + str(int(i*datatakingtime)) + ' s.') 
            else:
                if isinstance(yslice, list):
                    sq = np.average(img[yslice[0]:yslice[1],xslice[0]:xslice[1]],axis=0)
                    ax.scatter(pixelinfo, sq*norm_corrector*masker, marker = '.', label='t = ' + str(int(i*datatakingtime)) + ' s.')
                else:
                    sq = img[yslice,xslice[0]:xslice[1]]
                    ax.scatter(pixelinfo, sq*norm_corrector*masker, marker = '.', label='t = ' + str(int(i*datatakingtime)) + ' s.')
#             sqs.append(sq*norm_corrector*masker)
            sqs.append(sq*norm_corrector)
            i_s.append(i)
        if ylim == [5,3.3E3]:
            ax.set_title(r'$q_z′$ = ' + '0.21' + r' $nm^{-1}$')
        else:
            ax.set_title(r'$q_z′$ = ' + str(np.round(convert_pixel_to_q(0,y_avg)[7],decimals=2)) + r' $nm^{-1}$')
        q_z = str(np.round(convert_pixel_to_q(0,y_avg)[2],decimals=2))
        q_z_prime = str(np.round(convert_pixel_to_q(0,y_avg)[7],decimals=2))
        print('qz and y_avg are %s %s' %(q_z,y_avg))
    else: # if the data is fed in
        fig, ax = plt.subplots()
        ax.grid(color='grey', linestyle='-', which='both', axis = 'y', linewidth=1, alpha=0.2)
        for i in tqdm(range(len(sqs))):
            ax.scatter(pixelinfo, sqs[i], marker = '.', label='t = {0:.0f}'.format(i_s[i]*datatakingtime) + ' s.')
        if peakinset == True:
            left, bottom, width, height = leftbottomwidthheight
            ax2 = fig.add_axes([left, bottom, width, height])
            ax2.set_title('Cross Section')
            if loglogpeaktime:
                ax2.scatter(peakinfo[0,:],np.abs(peakinfo[1,:]), label='Peak positions')
                tt = peakinfo[0,:]
                dt = np.abs(peakinfo[1,:])
                ax2.set_xscale('log')
                ax2.set_yscale('log')
                ax2.set_ylim(dt[-1]-dt[-1]/30,dt[0]+dt[0]/30)
                ax2.set_yticks(np.round(np.linspace(dt[-1]-dt[-1]/30,dt[0]+dt[0]/30,num=4),decimals=3).tolist())
#                 ax2.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
                
                #do linear regression
                if linreg_onpeak:
                    try:
                        slope, intercept, r_value, p_value, std_err = stats.linregress(np.log(tt[1:]),np.log(dt[1:]))
                        # print(slope, intercept, r_value, p_value, std_err )
                        xvals, yvals = np.exp(np.asarray(np.log(tt))),np.exp(slope*np.asarray(np.log(tt))+intercept)
                        ax2.plot(xvals, yvals)#label='t^({0:.2f}) power law with \nintercept = {1:.2f} nm^(-1)'.format(slope,np.exp(intercept))
        #                 ax.set_xlabel('Time [s]')
        #                 ax.set_ylabel(r'q$_{//}$ [nm$^{-1}$]')
                        power_law_slope = '{0:.2f}'.format(slope)
                        power_law_slope =  '$^{'+ power_law_slope+ '}$'
                        ax2.annotate(r't' + power_law_slope, (xvals[len(xvals)//2],yvals[(len(xvals)//3)]), fontsize=16)
                    except:
                        None
                ax2.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
#                 ax2.xaxis.set_major_formatter(FormatStrFormatter('%.d'))
                ax2.set_ylabel(r'$q_{//}$ [$nm^{-1}$]' )
                ax2.set_xlabel(r'Time [s]')
                if peakinfo[1,:][len(dt)//2] < 0:
                    ax2.set_title('Location of \nfirst harmonic peak\n on the left side.')
                else:
                    ax2.set_title('Location of \nfirst harmonic peak\n on the right side.')
        
#                 labels = [item.get_text() for item in ax2.get_xticklabels()]
#                 labels[1] = 'Testing'
#                 print(labels)

#                 ax2.set_xticklabels([])
#                 ax2.get_xaxis().set_ticks([])
#                 ax2.set_xticks([1000])
#                 ax2.xaxis.set_major_formatter(FormatStrFormatter('%.0E'))
#                 ax2.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
            else:
                ax2.plot(peakinfo[0,:],peakinfo[1,:], '.k-')
                tt = peakinfo[0,:]
                dt = np.abs(peakinfo[1,:])
                ax2.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
            # plt.title(r'$q_z$ = ' + str(np.round(convert_pixel_to_q(0,y_avg)[2],decimals=2)) + r' $nm^{-1}$')
                ax2.set_ylabel(r'$q_{//}$ [$nm^{-1}$]' )
                ax2.set_xlabel(r'Time [s]')
                if peakinfo[1,:][len(dt)//2] < 0:
                    ax2.set_title('Location of \nfirst harmonic peak\n on the left side.')
                else:
                    ax2.set_title('Location of \nfirst harmonic peak\n on the right side.')
                
#                 ax2.set_ylim(dt[-1]-dt[-1]/30,dt[0]+dt[0]/30)
#             ax2.set_ylim()
#             ax2.set_xlim()
#             ax2.set_ylim(rms-4*std-rms,rms+3*std-rms)
            
        ax.set_title(r'$q_z′$ = ' + q_z + r' $nm^{-1}$')
    
    ax.set_ylabel(r'Normalized Intensity [$nm^4$]')
    ax.set_xlabel(r'$q_{//}$ [$nm^{-1}$]')
    # ax.legend(loc='lower left', ncol=2)
    ax.legend(loc='best', ncol=2)
    
    ax.set_xlim(pixelinfo[30],pixelinfo[-25])
    
#     plt.setp(ax2.get_xticklabels(), rotation=30, horizontalalignment='right')
    if logscale:
        if ylim:
            ax.set_ylim(ylim[0], ylim[1])
        ax.set_yscale('log')
    # if save == 1:
    #     plt.savefig('S_vs_q_timeslice_'+str(uid)+'.pdf')
    
    if save == 1:
        # current date and time
        now = datetime.now()
        # timestamp = datetime.timestamp(now)
        now = str(now)
        now = now.replace('-','')
        now = now.replace(':','')
        now = now.replace(' ','')
        index = now.index('.')
        now = now[:index]

        try:
            uid
        except NameError:
            print("well, uid WASN'T defined! saving in primary folder")
            # fp = data_dir + manual_name +'S_vs_q_timeslice_' + now + '.eps'
            fp = data_dir + manual_name +'S_vs_q_timeslice_' + now + '.png'
        else:
            print("uid was defined. Saving in respective folder")
            directory_exists = os.path.isdir(data_dir + '%s_'%(uid) +'/' + 'static_analysis/')
            if directory_exists == False:
                os.makedirs(data_dir + '%s_'%(uid) +'/' + 'static_analysis/')
            # fp = data_dir + '%s_'%(uid) +'/' + 'static_analysis/' +'S_vs_q_timeslice' + now + '.eps'
            fp = data_dir + '%s_'%(uid) +'/' + 'static_analysis/' +'S_vs_q_timeslice' + now + '.png'
        
        plt.savefig(fp,bbox_inches='tight', transparent=True) #
        
        fp_npy = data_dir + '%s_'%(uid) +'/' + 'static_analysis/' + '/I_vs_q_pixelinfo.npy'
        np.save(fp_npy, pixelinfo)
        fp_npy = data_dir + '%s_'%(uid) +'/' + 'static_analysis/' + '/I_vs_q_sq.npy'
        np.save(fp_npy, sqs)
       
    plt.show()
    metadata = select_frames + [startframe, endframe, frame_seperation, bin_num , xslice, yslice, SG , box_size, polynomial_order]
    
    return(pixelinfo,sqs, i_s, q_z,metadata,q_z_prime)
    
def read_and_get_sq_peak_q_at_different_t(select_frames = [], startframe = 0 , endframe = 0, peak = 0, logframe_separate = False, frame_seperation = 0, bin_num = 1, xslice = [0,2160], yslice = 1450, spline = False, SG = False, box_size  = 59, polynomial_order = 1, logscale = False, save = 0):
    """
    this is to plot the intensity along q// at different times.
    you have the abolity to apply SG here ... set SG = True and then box_size, polynomial_order will have to be specified.
    
   log scale = True will plot the intensity in y axis in log scale
   
   y slice is along horizontal axis of the detector
   you may want to specify xslice so that you are only looking around the peak. 
   
   if spline is enabled, spline fits will be done and 10 more data points are filled in between to find peaks with more precision
   
   eg if 
   start frame = 1, endframe = 10
   frame_sepeartion = 3
   you will have 1st, 4th, 7th, 10th frames to look from
   then, if bin_num = 3 ||| 0,1,2 will be averaged for 1st ||| 3,4,5 will be avearged for 4th, etc
   
    """
    from scipy import interpolate as sci_interpolate
    from scipy.signal import savgol_filter as sg1
    if logframe_separate:
        loop = np.round(np.geomspace(startframe,endframe,((endframe-startframe)//frame_seperation)),decimals=0).astype(int)
    else:
        loop = np.arange(startframe,endframe,frame_seperation)
    times = []
    qs = []
    max_I_sq = []
    
    lowbounds = []
    highbounds = []
    if isinstance(yslice, list):
        y_avg = (yslice[1]+yslice[0])//2
        print('y_avg:',y_avg)
    else:
        y_avg = yslice

    for i in tqdm(loop):
        img=FD.rdframe(i)
        for j in range(bin_num):
            img+=FD.rdframe(i+j-bin_num//2)
        pixelinfo = np.linspace(np.round(convert_pixel_to_q(xslice[0],y_avg)[1],decimals=2), np.round(convert_pixel_to_q(xslice[1],y_avg)[1],decimals=2),len(img[y_avg,xslice[0]:xslice[1]]))
        
        if SG:
            img = sgolay2d( img, window_size=box_size, order=polynomial_order)   
        
        if spline: # we will smoothened the splien fit again with SG if SG is enabled
            img = img[yslice[0]:yslice[1],xslice[0]:xslice[1]]
            img_shape = np.shape(img)
            x = np.arange(0, img_shape[1], 1)
            y = np.arange(0, img_shape[0], 1)
            xx, yy = np.meshgrid(x, y)
            img_raw = img[yy,xx] #np.sin(xx**2+yy**2)
            spline_f = sci_interpolate.interp2d(x, y, img_raw, kind='cubic')
            #yslice needs to be a list here!
            xnew = np.arange(0, img_shape[1], 0.08)
            ynew = np.arange(0, img_shape[0], 0.08)
#                 print(centery)
            ROI = spline_f(xnew, ynew)
            pixelinfo = np.linspace(np.round(convert_pixel_to_q(xslice[0],y_avg)[1],decimals=2), np.round(convert_pixel_to_q(xslice[1],y_avg)[1],decimals=2),len(xnew))
            The_slice = np.sum(ROI,axis=0)
            if SG:
                The_slice = sg1(The_slice, window_length = box_size, polyorder = polynomial_order)
#                 print('splined and smoothened')
        else:    # if spline is not enabled ... img which will be smoothed if SG is enabled  will be used instead 
            if isinstance(yslice, list):
                The_slice = np.average(img[yslice[0]:yslice[1],xslice[0]:xslice[1]],axis=0)
            else:
                The_slice = img[yslice,xslice[0]:xslice[1]]

        
        if peak == 0:
            index_max_sq = np.argmax(The_slice)
        else:
            q_y = []
            The_slice_index = np.arange(1, len(The_slice), 1)
            
            for j in The_slice_index:
                q_y.append(pixelinfo[j])
            
            index_max_sq = closest(q_y, peak)
        
        max_I = The_slice[index_max_sq]
        q = pixelinfo[index_max_sq]
        #write the peak information
        times.append(i*datatakingtime)
        qs.append(q)
        max_I_sq.append(max_I)
        
        #wrtie the half max information
        the_half_max_index_high_bound = find_nearest(The_slice[index_max_sq:], [max_I//2])[1]
        the_half_max_index_low_bound = find_nearest(The_slice[:index_max_sq], [max_I//2])[1]
        lowbound = pixelinfo[the_half_max_index_low_bound[0]]
        highbound = pixelinfo[the_half_max_index_high_bound[0]+index_max_sq]
        lowbounds.append(lowbound)
        highbounds.append(highbound)
    fig, ax = plt.subplots()
    if peak == 0:
        ax.scatter(times, qs, marker = '.', label=r'Position of the peak along $q_{//}$') 
    else:
        ax.scatter(times, qs, marker = '.', label = r'Half max of the $q_{//}$ = %s $nm^{-1}$'%(peak))
    ax.fill_between(np.asarray(times), np.asarray(lowbounds), np.asarray(highbounds), alpha=0.2, edgecolor='#1B2ACC', facecolor='#089FFF',linewidth=1, linestyle='dashdot', antialiased=True) 
    plt.title(r'$q_z$ = ' + str(np.round(convert_pixel_to_q(0,y_avg)[2],decimals=2)) + r' $nm^{-1}$')
    ax.set_ylabel(r'$q_{//}$ [$nm^{-1}$]') 
    ax.set_xlabel(r'Time [s]')
    ax.legend(loc='best')
#     ax.xlim(times[0],times[-1])
    
    from matplotlib.ticker import ScalarFormatter
    if logscale:
#         plt.gca().set_xlim(times[0],times[-1])
        ax.set_xscale('log')
        ax.xaxis.set_major_formatter(ScalarFormatter())
    
    if save == 1:
        # current date and time
        now = datetime.now()
        # timestamp = datetime.timestamp(now)
        now = str(now)
        now = now.replace('-','')
        now = now.replace(':','')
        now = now.replace(' ','')
        index = now.index('.')
        now = now[:index]

        try:
            uid
        except NameError:
            print("well, uid WASN'T defined! saving in primary folder")
            # fp = data_dir + manual_name +'Peakpos_vs_t_' + now + '.eps'
            fp = data_dir + manual_name +'Peakpos_vs_t_' + now + '.png'
        else:
            print("uid was defined. Saving in respective folder")
            directory_exists = os.path.isdir(data_dir + '%s_'%(uid) +'/' + 'static_analysis/')
            if directory_exists == False:
                os.makedirs(data_dir + '%s_'%(uid) +'/' + 'static_analysis/')
            # fp = data_dir + '%s_'%(uid) +'/' + 'static_analysis/' +'Peakpos_vs_t_' + now + '.eps'
            fp = data_dir + '%s_'%(uid) +'/' + 'static_analysis/' +'Peakpos_vs_t_' + now + '.png'
        
        plt.savefig(fp,bbox_inches='tight') #
    plt.show()
    
    plt.figure()
    if peak == 0:
        plt.scatter(times, max_I_sq, marker = '.', label=r'Intensity of the peak along $q_{//}$') 
    else:
        plt.scatter(times, max_I_sq, marker = '.', label = r'Intensity at $q_{//}$ = %s $nm^{-1}$'%(peak))
    # print('y_avg:',y_avg)
    # print('q_z:', str(np.round(convert_pixel_to_q(0,y_avg)[2],decimals=2)))
    plt.title(r'$q_z$ = ' + str(np.round(convert_pixel_to_q(0,y_avg)[2],decimals=2)) + r' $nm^{-1}$')
    plt.ylabel('Intensity [A.U.]')
    plt.xlabel(r'Time [s]')
    plt.legend(loc='best')
#     plt.gca().set_ylim(1, 40000.0)
#     plt.yscale('log')

    if save == 1:
        # current date and time
        now = datetime.now()
        # timestamp = datetime.timestamp(now)
        now = str(now)
        now = now.replace('-','')
        now = now.replace(':','')
        now = now.replace(' ','')
        index = now.index('.')
        now = now[:index]

        try:
            uid
        except NameError:
            print("well, uid WASN'T defined! saving in primary folder")
            # fp = data_dir + manual_name +'I_vs_t_@peak_' + now + '.eps'
            fp = data_dir + manual_name +'I_vs_t_@peak_' + now + '.png'
        else:
            print("uid was defined. Saving in respective folder")
            directory_exists = os.path.isdir(data_dir + '%s_'%(uid) +'/' + 'static_analysis/')
            if directory_exists == False:
                os.makedirs(data_dir + '%s_'%(uid) +'/' + 'static_analysis/')
            # fp = data_dir + '%s_'%(uid) +'/' + 'static_analysis/' +'I_vs_t_@peak_' + now + '.eps'
            fp = data_dir + '%s_'%(uid) +'/' + 'static_analysis/' +'I_vs_t_@peak_' + now + '.png'
        
        plt.savefig(fp,bbox_inches='tight') #
    plt.show()
    return(times,qs,lowbounds,highbounds,max_I_sq)

        

    

            
############################################################################################################
########   xxxxxxxxxxxxxxxxxxxx plot Sq vs q END   xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx ############
############################################################################################################
#######sgolay2d from Peco's CHX package, would conflict with the sgolay2d in PyCHX, comment out for now!
# def sgolay2d ( z, window_size, order, derivative=None):
#     """
#     """
#     # number of terms in the polynomial expression
#     n_terms = ( order + 1 ) * ( order + 2)  / 2.0

#     if  window_size % 2 == 0:
#         raise ValueError('window_size must be odd')

#     if window_size**2 < n_terms:
#         raise ValueError('order is too high for the window size')

#     half_size = window_size // 2

#     # exponents of the polynomial. 
#     # p(x,y) = a0 + a1*x + a2*y + a3*x^2 + a4*y^2 + a5*x*y + ... 
#     # this line gives a list of two item tuple. Each tuple contains 
#     # the exponents of the k-th term. First element of tuple is for x
#     # second element for y.
#     # Ex. exps = [(0,0), (1,0), (0,1), (2,0), (1,1), (0,2), ...]
#     exps = [ (k-n, n) for k in range(order+1) for n in range(k+1) ]

#     # coordinates of points
#     ind = np.arange(-half_size, half_size+1, dtype=float64)
#     dx = np.repeat( ind, window_size )
#     dy = np.tile( ind, [window_size, 1]).reshape(window_size**2, )

#     # build matrix of system of equation
#     A = np.empty( (window_size**2, len(exps)) )
#     for i, exp in enumerate( exps ):
#         A[:,i] = (dx**exp[0]) * (dy**exp[1])

#     # pad input array with appropriate values at the four borders
#     new_shape = z.shape[0] + 2*half_size, z.shape[1] + 2*half_size
#     Z = np.zeros( (new_shape) )
#     # top band
#     band = z[0, :]
#     Z[:half_size, half_size:-half_size] =  band -  np.abs( np.flipud( z[1:half_size+1, :] ) - band )
#     # bottom band
#     band = z[-1, :]
#     Z[-half_size:, half_size:-half_size] = band  + np.abs( np.flipud( z[-half_size-1:-1, :] )  -band )
#     # left band
#     band = np.tile( z[:,0].reshape(-1,1), [1,half_size])
#     Z[half_size:-half_size, :half_size] = band - np.abs( np.fliplr( z[:, 1:half_size+1] ) - band )
#     # right band
#     band = np.tile( z[:,-1].reshape(-1,1), [1,half_size] )
#     Z[half_size:-half_size, -half_size:] =  band + np.abs( np.fliplr( z[:, -half_size-1:-1] ) - band )
#     # central band
#     Z[half_size:-half_size, half_size:-half_size] = z

#     # top left corner
#     band = z[0,0]
#     Z[:half_size,:half_size] = band - np.abs( np.flipud(np.fliplr(z[1:half_size+1,1:half_size+1]) ) - band )
#     # bottom right corner
#     band = z[-1,-1]
#     Z[-half_size:,-half_size:] = band + np.abs( np.flipud(np.fliplr(z[-half_size-1:-1,-half_size-1:-1]) ) - band )

#     # top right corner
#     band = Z[half_size,-half_size:]
#     Z[:half_size,-half_size:] = band - np.abs( np.flipud(Z[half_size+1:2*half_size+1,-half_size:]) - band )
#     # bottom left corner
#     band = Z[-half_size:,half_size].reshape(-1,1)
#     Z[-half_size:,:half_size] = band - np.abs( np.fliplr(Z[-half_size:, half_size+1:2*half_size+1]) - band )

#     # solve system and convolve
#     if derivative == None:
#         m = np.linalg.pinv(A)[0].reshape((window_size, -1))
#         return scipy.signal.fftconvolve(Z, m, mode='valid')
#     elif derivative == 'col':
#         c = np.linalg.pinv(A)[1].reshape((window_size, -1))
#         return scipy.signal.fftconvolve(Z, -c, mode='valid')
#     elif derivative == 'row':
#         r = np.linalg.pinv(A)[2].reshape((window_size, -1))
#         return scipy.signal.fftconvolve(Z, -r, mode='valid')
#     elif derivative == 'both':
#         c = np.linalg.pinv(A)[1].reshape((window_size, -1))
#         r = np.linalg.pinv(A)[2].reshape((window_size, -1))
#         return scipy.signal.fftconvolve(Z, -r, mode='valid'), scipy.signal.fftconvolve(Z, -c, mode='valid')