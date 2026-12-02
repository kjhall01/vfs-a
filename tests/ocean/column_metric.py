import torch


class ColumnMetric:
    """One m² column: two native velocity DOFs u,v with metric rho*h each."""
    def __init__(self):
        self.nCells=1;self.nEdges=2
        self.cell_xyz=torch.tensor([[0.,0.,1.]],dtype=torch.float64)
        self.edge_xyz=self.cell_xyz.expand(2,3)
        self.edge_normal=torch.tensor([[1.,0.,0.],[0.,1.,0.]],dtype=torch.float64)
        self.cell_area=torch.ones(1,dtype=torch.float64)
        self.dc_edge=self.dv_edge=torch.ones(2,dtype=torch.float64)
        self.cellsOnEdge=torch.zeros(2,2,dtype=torch.int64)
        self.edge_side_area=torch.full((2,2),.5,dtype=torch.float64)
    def cell_to_edge(self,x):return x.expand(2,*x.shape[1:])
    def cell_wind_vector(self,u):return torch.stack((u[0],u[1],torch.zeros_like(u[0])), -1)[None]
