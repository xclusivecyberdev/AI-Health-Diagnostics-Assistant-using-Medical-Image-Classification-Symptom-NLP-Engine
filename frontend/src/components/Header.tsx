import React from 'react'
import { useNavigate } from 'react-router-dom'
import {
  AppBar,
  Toolbar,
  Typography,
  Button,
  Box,
} from '@mui/material'
import {
  Home as HomeIcon,
  Image as ImageIcon,
  Description as DescriptionIcon,
  MergeType as MergeIcon,
} from '@mui/icons-material'

const Header: React.FC = () => {
  const navigate = useNavigate()

  return (
    <AppBar position="static">
      <Toolbar>
        <Typography
          variant="h6"
          component="div"
          sx={{ flexGrow: 1, cursor: 'pointer' }}
          onClick={() => navigate('/')}
        >
          🏥 AI Health Diagnostics Assistant
        </Typography>

        <Box sx={{ display: 'flex', gap: 1 }}>
          <Button
            color="inherit"
            startIcon={<HomeIcon />}
            onClick={() => navigate('/')}
          >
            Home
          </Button>
          <Button
            color="inherit"
            startIcon={<ImageIcon />}
            onClick={() => navigate('/image-analysis')}
          >
            Image Analysis
          </Button>
          <Button
            color="inherit"
            startIcon={<DescriptionIcon />}
            onClick={() => navigate('/symptom-analysis')}
          >
            Symptoms
          </Button>
          <Button
            color="inherit"
            startIcon={<MergeIcon />}
            onClick={() => navigate('/combined-analysis')}
          >
            Combined
          </Button>
        </Box>
      </Toolbar>
    </AppBar>
  )
}

export default Header
