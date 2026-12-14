from stimuli import practice,tests
from train import facts
extra=[
('Which vessel carries the expedition?','Tell me the ship name.','What do they call the ship?'),
('Who leads the crew?','Tell me the captain name.','Who is in charge of Iris?'),
('Where did Mira set sail?','Tell me the home port.','Which port did Mira depart from?'),
('What does Iris transport?','Tell me the shipment.','Which stone is in the hold?'),
('Who takes delivery?','Tell me who accepts the jade.','Who is the consignee?'),
('Where does Oren reside?','Tell me the island name.','Which island houses Oren?'),
('How does the beacon glow?','Tell me the signal color.','What shade is the beacon light?'),
('When will Iris dock?','Tell me the landing time.','When is the ship due?')]
forms=[(*practice[i],*extra[i]) for i in range(8)]
reserved={
'short':['Which ship joined the voyage?','Who runs the ship?','Where was the voyage launched?','What freight is Iris hauling?','Who awaits the shipment?','Where is Oren based?','What colour shines on Nilo?','When is landfall expected?'],
'situation':['The hull needs lettering. What name belongs there?','The crew needs orders. Whom should they consult?','I need the starting port for the manifest. Which one was it?','The customs officer asks what is in the hold. What do I say?','A courier needs a signature for the jade. Whose?','I am sending Oren a parcel. Which island goes on the label?','I am painting the beacon beam. Which pigment should I use?','I am arranging a welcome at the pier. When is Iris due?'],
'relation':['What was the vessel that Mira commanded called?','Who was responsible for navigating Iris as captain?','Which city did Mira leave behind at departure?','What was being delivered to Oren?','Who was expecting the cargo carried by Iris?','What is the name of the island where the recipient lives?','In what color does the island send its light signal?','At which part of the day does the ship make port?']}
prior={s.casefold() for group in tests.values() for s in group}
fresh={s.casefold() for group in reserved.values() for s in group}
assert len(fresh)==24 and not fresh.intersection(prior|{s.casefold() for g in forms for s in g})

