
def get_chest_xray_labels():
    """
    Returns the list of 14 NIH pathology labels in the exact order expected by the model.
    """
    labels = [
        'Cardiomegaly', 'Emphysema', 'Effusion', 'Hernia', 'Infiltration',
        'Mass', 'Nodule', 'Atelectasis', 'Pneumothorax', 'Pleural_Thickening',
        'Pneumonia', 'Fibrosis', 'Edema', 'Consolidation'
    ]
    return labels

if __name__ == '__main__':
    print("This is label_utils.py. Ready for import.")
    print("Labels: ", get_chest_xray_labels())
