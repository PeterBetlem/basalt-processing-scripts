"""Rebuild retained S5 and S7 through their original calculations at line width."""
from pathlib import Path
import importlib.util
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.table import Table
from matplotlib.figure import Figure

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def render(kind):
    if kind=='s5':
        source=HERE
        module=load('s5_source',source/'build_s5.py')
        dimensions=(6.30,4.80)
        original_stem='Draft_S5_sample_centred'
        new_stem='S5_FINAL_20261110'
    elif kind=='s7':
        source=ROOT/'S7_final_reconstruction_20261109'
        module=load('s7_source',source/'build_s7.py')
        module.MATCHES=source/'final_reconstruction_xtekct_matches.csv'
        dimensions=(6.30,5.00)
        original_stem='Draft_S7_final_reconstruction_metadata'
        new_stem='S7_full_width_colour_DRAFT'
    else:raise ValueError(kind)
    module.HERE=HERE
    old_subplots=plt.subplots;old_title=Axes.set_title
    old_table=Table.set_fontsize;old_savefig=Figure.savefig
    def subplots(*args,**kwargs):
        kwargs['figsize']=dimensions
        if kind=='s7':
            args=(2,1)
            kwargs['gridspec_kw']={'height_ratios':[1,1.15]}
        return old_subplots(*args,**kwargs)
    def title(self,label,*args,**kwargs):
        if kind=='s5':
            if 'Reconstructed CT section' in label:
                label=label.split('  ')[0]+'  CT section, '+label.split(', ')[-1]
            elif 'Radial CT profile' in label:
                label=label.split('  ')[0]+'  Radial profile, '+label.split(', ')[-1]
        kwargs['fontsize']=8.2
        return old_title(self,label,*args,**kwargs)
    def table_font(self,size):return old_table(self,min(size,8))
    def savefig(self,*args,**kwargs):
        if kind=='s7':
            self.subplots_adjust(top=.96,bottom=.05,left=.16,right=.98,hspace=.70)
        if kind=='s5' and not getattr(self,'_compact_s5',False):
            # Close the inter-row gap, then fit the gray scale beside A.
            self.subplots_adjust(hspace=0)
            first=self.axes[0].get_position()
            colourbar=self.axes[6]
            colourbar.set_position([first.x0-.018,first.y0,.012,first.height])
            colourbar.yaxis.label.set_fontsize(self.axes[3].yaxis.label.get_size())
            colourbar.yaxis.label.set_text('Intensity (10³ CT units)')
            colourbar.tick_params(labelsize=self.axes[3].yaxis.get_ticklabels()[0].get_fontsize())
            for ax in self.axes[:3]:
                # The retained white bar becomes the halo for the common
                # black-on-white 5 mm annotation used by S2/S3.
                bar=ax.lines[1]
                bar.set_linewidth(3.4)
                ax.plot(bar.get_xdata(),bar.get_ydata(),color='black',lw=1.8,zorder=bar.get_zorder()+1)
                label=next(t for t in ax.texts if t.get_text()=='5 mm')
                label.set_color('black')
                label.set_bbox(dict(facecolor='white',edgecolor='#333333',linewidth=.5,pad=1))
            for ax in self.axes[4:6]:
                ax.set_ylabel('')
                ax.tick_params(labelleft=False)
            for ax in self.axes[3:6]:
                # Same x label under D, E and F.
                ax.set_xlabel('Radius (mm)')
            self.axes[3].set_ylabel('Intensity (10³ CT units)')
            for annotation in list(self.axes[3].texts):
                if 'Sample matrix' in annotation.get_text():
                    annotation.set_text('Matrix median\n(shade: IQR)')
                    annotation.set_position((1.1,19000))
                    annotation.arrow_patch.set_visible(False)
                elif 'Outside sample' in annotation.get_text():
                    annotation.remove()
            for line in list(self.axes[3].lines):
                if line.get_marker()=='o':
                    if line.get_color() in ('#9a4d00','#005b91'):
                        line.remove()
            outside=self.axes[4]
            outside.annotate('Outside median\n(shade: IQR)',xy=(.5,14500),xytext=(.5,14500),
                             color='#9a4d00',fontsize=8,
                             bbox={'facecolor':'white','edgecolor':'none','alpha':.85})
            self._compact_s5=True
        kwargs['dpi']=600
        return old_savefig(self,*args,**kwargs)
    plt.subplots=subplots;Axes.set_title=title
    Table.set_fontsize=table_font;Figure.savefig=savefig
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42})
    try:module.build()
    finally:
        plt.subplots=old_subplots;Axes.set_title=old_title
        Table.set_fontsize=old_table;Figure.savefig=old_savefig
    for ext in ('png','pdf'):
        (HERE/f'{original_stem}.{ext}').replace(HERE/f'{new_stem}.{ext}')

if __name__=='__main__':
    render('s5')
    render('s7')
